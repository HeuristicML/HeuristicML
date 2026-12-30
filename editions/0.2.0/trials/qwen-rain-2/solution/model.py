import numpy as np, cv2, glob, os, sys, time
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.ensemble import ExtraTreesClassifier

TH=[16,74,133,160,181,219]
BINS=np.array([0,1,16,74,133,160,181,219,256])
# class index of first bin >= threshold
CI=[int(np.digitize(th,BINS[1:-1])) for th in TH]

# ---------------- motion / advection ----------------
def phase_flow(a,b,tile=64,stride=32):
    H,W=a.shape
    win=cv2.createHanningWindow((tile,tile),cv2.CV_32F)
    ys=list(range(0,H-tile+1,stride)); xs=list(range(0,W-tile+1,stride))
    ny=len(ys); nx=len(xs)
    fx=np.zeros((ny,nx),np.float32); fy=np.zeros((ny,nx),np.float32); resp=np.zeros((ny,nx),np.float32)
    for i,y in enumerate(ys):
        for j,x in enumerate(xs):
            pa=a[y:y+tile,x:x+tile].copy(); pb=b[y:y+tile,x:x+tile].copy()
            if pa.std()<1e-3 or pb.std()<1e-3: continue
            (dx,dy),r=cv2.phaseCorrelate(pa,pb,win)
            fx[i,j]=dx; fy[i,j]=dy; resp[i,j]=r
    m=resp>0.05
    if m.sum()>0:
        gx0=np.average(fx[m],weights=resp[m]); gy0=np.average(fy[m],weights=resp[m])
    else: gx0=gy0=0.0
    fx[~m]=gx0; fy[~m]=gy0
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    gy=(yy-tile/2)/stride; gx=(xx-tile/2)/stride
    FX=map_coordinates(fx,[gy,gx],order=1,mode='nearest')
    FY=map_coordinates(fy,[gy,gx],order=1,mode='nearest')
    return FX,FY,resp

def est_flow(x,npairs=3,smooth=3.0):
    fxs=[];fys=[];ws=[]
    for k in range(npairs):
        a=x[-1-npairs+k]; b=x[-npairs+k]
        fx,fy,r=phase_flow(a,b)
        fxs.append(fx);fys.append(fy);ws.append(r.mean()+0.01)
    ws=np.array(ws); ws/=ws.sum()
    fx=sum(w*f for w,f in zip(ws,fxs)); fy=sum(w*f for w,f in zip(ws,fys))
    if smooth>0:
        fx=gaussian_filter(fx,smooth); fy=gaussian_filter(fy,smooth)
    return fx,fy

def warp(img,fx,fy):
    H,W=img.shape
    xx,yy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
    return cv2.remap(img,xx-fx,yy-fy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)

def advect_series(x,fx,fy):
    cur=x[-1].copy(); out=[]
    for t in range(12):
        cur=warp(cur,fx,fy); out.append(cur.copy())
    return np.stack(out)

def make_features(inp):
    x=inp.astype(np.float32)
    fx,fy=est_flow(x)
    A=advect_series(x,fx,fy)
    last=x[-1]
    more=warp(A[-1],fx,fy)
    A_ext=np.concatenate([last[None],A,more[None]],axis=0)
    prev=x[-2]
    B=[]; cur=prev.copy()
    for t in range(13):
        cur=warp(cur,fx,fy)
        if t>=1: B.append(cur.copy())
    B=np.stack(B[:12])
    flowmag=np.sqrt(fx*fx+fy*fy)
    feats=[]
    for l in range(12):
        a=A[l]
        mean3=cv2.boxFilter(a,-1,(3,3))
        mean5=cv2.boxFilter(a,-1,(5,5))
        mean15=cv2.boxFilter(a,-1,(15,15))
        mean31=cv2.boxFilter(a,-1,(31,31))
        max5=cv2.dilate(a,np.ones((5,5),np.uint8))
        max9=cv2.dilate(a,np.ones((9,9),np.uint8))
        sq=cv2.boxFilter(a*a,-1,(5,5))
        std5=np.sqrt(np.maximum(sq-mean5*mean5,0))
        trend=a-B[l]
        gx=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3)
        grad=np.sqrt(gx*gx+gy*gy)
        lead=np.full_like(a,(l+1)/12.0)
        aprev=A_ext[l]; anext=A_ext[l+2]
        f=np.stack([a,mean3,mean5,mean15,mean31,max5,max9,std5,trend,grad,lead,aprev,anext,flowmag,last],axis=-1)
        feats.append(f)
    return feats

# ---------------- sampling / training ----------------
def sample_lead(feat,y,rng,per_group=250):
    groups=[(y<16),(y>=16)&(y<74),(y>=74)]
    idxs=[];weights=[]
    for g in groups:
        idxg=np.flatnonzero(g)
        if len(idxg)==0: continue
        k=min(per_group,len(idxg))
        sel=rng.choice(idxg,k,replace=False)
        w=len(idxg)/k
        idxs.append(sel); weights.append(np.full(k,w,np.float32))
    idx=np.concatenate(idxs); w=np.concatenate(weights)
    return feat[idx],y[idx],w

def build_samples(files,rng,per_group=250):
    X=[];Y=[];W=[]
    for f in files:
        inp=np.load(f)
        tgt=np.load(os.path.join(os.path.dirname(os.path.dirname(f)),'target',os.path.basename(f)))
        feats=make_features(inp)
        for l in range(12):
            feat=feats[l].reshape(-1,feats[l].shape[-1]); y=tgt[l].ravel()
            xf,yf,wf=sample_lead(feat,y,rng,per_group)
            X.append(xf);Y.append(yf);W.append(wf)
    X=np.concatenate(X).astype(np.float32);Y=np.concatenate(Y);W=np.concatenate(W)
    Yb=np.digitize(Y,BINS[1:-1])
    return X,Yb,W

def fit_model(X,Y,W):
    clf=ExtraTreesClassifier(n_estimators=30,max_depth=18,min_samples_leaf=20,
                             max_features=0.8,n_jobs=4,random_state=0)
    clf.fit(X,Y,sample_weight=W)
    return clf

def best_cutoff(p,t,nbins=2000):
    edges=np.linspace(0,1,nbins+1)
    tot,_=np.histogram(p,bins=edges)
    hit,_=np.histogram(p,bins=edges,weights=t.astype(np.float64))
    tot_c=np.cumsum(tot[::-1])[::-1]
    hit_c=np.cumsum(hit[::-1])[::-1]
    total_pos=t.sum()
    miss=total_pos-hit_c; fa=tot_c-hit_c
    csi=hit_c/(hit_c+miss+fa+1e-4)
    k=int(np.argmax(csi))
    return float(edges[k])

DEFAULT_CUTS=[0.38,0.33,0.26,0.16,0.15,0.10]

def calibrate(clf,devfiles):
    if not devfiles:
        return list(DEFAULT_CUTS)
    P=[[] for _ in range(6)]; T=[[] for _ in range(6)]
    for f in devfiles:
        inp=np.load(f)
        tgt=np.load(os.path.join(os.path.dirname(os.path.dirname(f)),'target',os.path.basename(f)))
        feats=make_features(inp)
        for l in range(12):
            feat=feats[l].reshape(-1,feats[l].shape[-1])
            p=clf.predict_proba(feat)
            for i in range(6):
                P[i].append(p[:,CI[i]:].sum(axis=1))
                T[i].append(tgt[l].ravel()>=TH[i])
    cuts=[]
    for i in range(6):
        p=np.concatenate(P[i]); t=np.concatenate(T[i])
        cuts.append(best_cutoff(p,t))
    return cuts

def predict_file(clf,f,cuts):
    inp=np.load(f)
    feats=make_features(inp)
    out=np.zeros((12,384,384),np.uint8)
    for l in range(12):
        feat=feats[l].reshape(-1,feats[l].shape[-1])
        p=clf.predict_proba(feat).reshape(384,384,8)
        val=np.zeros((384,384),np.float32)
        for i in range(6):
            pth=p[:,:,CI[i]:].sum(axis=-1)
            val=np.where(pth>=cuts[i],TH[i],val)
        out[l]=val.astype(np.uint8)
    return out

def main():
    t0=time.time()
    test_dir=os.environ.get('TEST_DIR','/data/test')
    out_dir='/output'; os.makedirs(out_dir,exist_ok=True)
    trainfs=sorted(glob.glob('/data/train/input/*.npy'))
    devfs=sorted(glob.glob('/data/dev/input/*.npy'))
    rng=np.random.default_rng(0)
    # fit on train, calibrate cutoffs on held-out dev
    Xtr,Ytr,Wtr=build_samples(trainfs,rng)
    clf_tr=fit_model(Xtr,Ytr,Wtr)
    cuts=calibrate(clf_tr,devfs)
    sys.stderr.write('cutoffs %s\n'%np.round(cuts,4))
    # refit on train+dev for final model
    if devfs:
        Xdv,Ydv,Wdv=build_samples(devfs,rng)
        X=np.concatenate([Xtr,Xdv]);Y=np.concatenate([Ytr,Ydv]);W=np.concatenate([Wtr,Wdv])
        clf=fit_model(X,Y,W)
    else:
        clf=clf_tr
    sys.stderr.write('fit+calib time %.1fs\n'%(time.time()-t0))
    fs=sorted(glob.glob(os.path.join(test_dir,'input','*.npy')))
    for f in fs:
        pred=predict_file(clf,f,cuts)
        np.save(os.path.join(out_dir,os.path.basename(f)),pred)
    sys.stderr.write('total time %.1fs, %d files\n'%(time.time()-t0,len(fs)))

if __name__=='__main__':
    main()
