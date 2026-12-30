import numpy as np, cv2
from scipy import ndimage

THS=(16,74,133,160,181,219)

def prep_img(a, mode='raw', blur=0.0):
    x=a.astype(np.float32)
    if mode=='raw': pass
    elif mode=='gamma50': x=255.0*np.sqrt(np.maximum(x,0)/255.0)
    elif mode=='gamma65': x=255.0*(np.maximum(x,0)/255.0)**0.65
    elif mode=='gamma75': x=255.0*(np.maximum(x,0)/255.0)**0.75
    elif mode=='pow125': x=255.0*(np.maximum(x,0)/255.0)**1.25
    elif mode=='pow15': x=255.0*(np.maximum(x,0)/255.0)**1.5
    elif mode=='square': x=255.0*(np.maximum(x,0)/255.0)**2
    elif mode=='th16': x=(x>=16).astype(np.float32)*255
    elif mode=='th74': x=(x>=74).astype(np.float32)*255
    elif mode=='th133': x=(x>=133).astype(np.float32)*255
    elif mode=='th160': x=(x>=160).astype(np.float32)*255
    elif mode=='soft74': x=np.maximum(x-74,0)*2.0
    elif mode=='soft32': x=np.maximum(x-32,0)*2.0
    elif mode.startswith('clip'):
        x=np.minimum(x,float(mode[4:]))
    if blur>0: x=cv2.GaussianBlur(x,(0,0),blur)
    return np.clip(x,0,255).astype(np.uint8)

def farne_flow(prev,next,mode='raw',blur=0.,win=61,levels=3,pyr=0.5,iters=1,poly_n=5,poly_sigma=1.2,flags=0):
    p=prep_img(prev,mode,blur); n=prep_img(next,mode,blur)
    return cv2.calcOpticalFlowFarneback(p,n,None,pyr_scale=pyr,levels=levels,winsize=win,iterations=iters,poly_n=poly_n,poly_sigma=poly_sigma,flags=flags)

def advect_from_last(last, flow, scale=1.0, interp=cv2.INTER_LINEAR):
    H,W=last.shape
    yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
    lf=last.astype(np.float32)
    out=np.empty((12,H,W),np.uint8)
    for k in range(1,13):
        mx=np.ascontiguousarray(xx - (k*scale)*flow[:,:,0],dtype=np.float32)
        my=np.ascontiguousarray(yy - (k*scale)*flow[:,:,1],dtype=np.float32)
        w=cv2.remap(lf,mx,my,interp,borderMode=cv2.BORDER_REPLICATE)
        out[k-1]=np.clip(w,0,255).astype(np.uint8)
    return out

def fb_member(a,mode='raw',win=61,gap=3,scale=1.0,poly_sigma=1.2):
    fl=farne_flow(a[12-gap],a[12],mode=mode,blur=0.,win=win,levels=3,pyr=0.5,iters=1,poly_n=5,poly_sigma=poly_sigma)/gap
    return advect_from_last(a[-1],fl,scale=scale)

def lk_sparse(prev,next,mode='raw',blur=1.0,gap=1,maxCorners=3000,quality=0.005,minDist=6,blockSize=7,winSize=21,levels=3,fb_thresh=1.0,max_speed=25.0,cell=48,gsmooth=20.0):
    p=prep_img(prev,mode,blur); n=prep_img(next,mode,blur)
    pts=cv2.goodFeaturesToTrack(p,maxCorners=maxCorners,qualityLevel=quality,minDistance=minDist,blockSize=blockSize)
    if pts is None or len(pts)<5:
        return np.zeros((p.shape[0],p.shape[1],2),np.float32)
    lk_kw=dict(winSize=(winSize,winSize),maxLevel=levels,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,30,0.01))
    p1,st1,err1=cv2.calcOpticalFlowPyrLK(p,n,pts,None,**lk_kw)
    if p1 is None:
        return np.zeros((p.shape[0],p.shape[1],2),np.float32)
    p0b,st2,err2=cv2.calcOpticalFlowPyrLK(n,p,p1,None,**lk_kw)
    st=(st1.ravel()==1)&(st2.ravel()==1)
    fb=np.linalg.norm((p0b.reshape(-1,2)-pts.reshape(-1,2)),axis=1)
    vel=(p1.reshape(-1,2)-pts.reshape(-1,2))
    spd=np.linalg.norm(vel,axis=1)/max(gap,1)
    ok=st&(fb<fb_thresh)&(spd<max_speed)&np.isfinite(vel).all(axis=1)
    xy=pts.reshape(-1,2)[ok]; v=vel[ok]/gap
    if len(xy)<5:
        return np.zeros((p.shape[0],p.shape[1],2),np.float32)
    H,W=p.shape
    ny=(H+cell-1)//cell; nx=(W+cell-1)//cell
    vx=np.full((ny,nx),np.nan); vy=np.full((ny,nx),np.nan)
    ix=(xy[:,0]//cell).astype(int).clip(0,nx-1); iy=(xy[:,1]//cell).astype(int).clip(0,ny-1)
    for j in range(ny):
        for i in range(nx):
            m=(ix==i)&(iy==j)
            if m.any():
                vx[j,i]=np.median(v[m,0]); vy[j,i]=np.median(v[m,1])
    mask=np.isnan(vx)
    if mask.any():
        inds=ndimage.distance_transform_edt(mask,return_distances=False,return_indices=True)
        vx[mask]=vx[tuple(inds)][mask]; vy[mask]=vy[tuple(inds)][mask]
    vxd=cv2.resize(vx.astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)
    vyd=cv2.resize(vy.astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)
    fl=np.stack([vxd,vyd],axis=2)
    if gsmooth>0: fl=cv2.GaussianBlur(fl,(0,0),gsmooth)
    return fl.astype(np.float32)

def lk_member(a,gap=3,quality=0.02,blur=0.0,cell=48,gsmooth=20.0,winSize=21):
    fl=lk_sparse(a[12-gap],a[12],mode='raw',blur=blur,gap=gap,quality=quality,maxCorners=3000,cell=cell,gsmooth=gsmooth,winSize=winSize)
    return advect_from_last(a[-1],fl)

def block_flow(prev,next,mode='raw',blur=0.,gap=3,tmpl=48,stride=24,search=28,minstd=2.0,minpeak=0.25,gsmooth=18.0):
    p=prep_img(prev,mode,blur).astype(np.float32); n=prep_img(next,mode,blur).astype(np.float32)
    H,W=p.shape
    xs=list(range(0,W-tmpl+1,stride)); ys=list(range(0,H-tmpl+1,stride))
    pts=[]; vels=[]
    for y0 in ys:
        for x0 in xs:
            tp=p[y0:y0+tmpl,x0:x0+tmpl]
            sd=tp.std()
            if sd<minstd: continue
            sy0=max(0,y0-search); sy1=min(H,y0+tmpl+search); sx0=max(0,x0-search); sx1=min(W,x0+tmpl+search)
            sr=n[sy0:sy1,sx0:sx1]
            if sr.shape[0]<tmpl or sr.shape[1]<tmpl: continue
            res=cv2.matchTemplate(sr,tp,cv2.TM_CCOEFF_NORMED)
            _,mx,_,mxl=cv2.minMaxLoc(res)
            if mx<minpeak: continue
            px,py=mxl
            def sub(a,b,c):
                d=a-2*b+c
                return 0.0 if abs(d)<1e-8 else float(np.clip(0.5*(a-c)/d,-0.5,0.5))
            ox=sub(res[py,px-1],res[py,px],res[py,px+1]) if 0<px<res.shape[1]-1 else 0.
            oy=sub(res[py-1,px],res[py,px],res[py+1,px]) if 0<py<res.shape[0]-1 else 0.
            dx=sx0+px+ox-x0; dy=sy0+py+oy-y0
            if abs(dx)>search+1 or abs(dy)>search+1: continue
            pts.append([x0+tmpl/2,y0+tmpl/2]); vels.append([dx/gap,dy/gap])
    if len(pts)<4: return np.zeros((H,W,2),np.float32)
    pts=np.array(pts); vels=np.array(vels)
    gy=(H+15)//16; gx=(W+15)//16
    vxg=np.full((gy,gx),np.nan); vyg=np.full((gy,gx),np.nan)
    ix=np.clip((pts[:,0]/16).astype(int),0,gx-1); iy=np.clip((pts[:,1]/16).astype(int),0,gy-1)
    for j in range(gy):
        for i in range(gx):
            m=(ix==i)&(iy==j)
            if m.any():
                vxg[j,i]=np.median(vels[m,0]); vyg[j,i]=np.median(vels[m,1])
    mask=np.isnan(vxg)
    if mask.any():
        inds=ndimage.distance_transform_edt(mask,return_distances=False,return_indices=True)
        vxg[mask]=vxg[tuple(inds)][mask]; vyg[mask]=vyg[tuple(inds)][mask]
    vx=cv2.resize(vxg.astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)
    vy=cv2.resize(vyg.astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)
    fl=np.stack([vx,vy],axis=2)
    if gsmooth>0: fl=cv2.GaussianBlur(fl,(0,0),gsmooth)
    return fl.astype(np.float32)

# method definitions list (name, callable taking a)
MEMBERS = [
 ('fb61g3',      lambda a: fb_member(a,mode='raw',win=61,gap=3)),
 ('fb41g3',      lambda a: fb_member(a,mode='raw',win=41,gap=3)),
 ('fb61g4',      lambda a: fb_member(a,mode='raw',win=61,gap=4)),
 ('fb61g2',      lambda a: fb_member(a,mode='raw',win=61,gap=2)),
 ('fb61g3_g50',  lambda a: fb_member(a,mode='gamma50',win=61,gap=3)),
 ('fb61g3_s09',  lambda a: fb_member(a,mode='raw',win=61,gap=3,scale=0.9)),
 ('fbmode_th133',lambda a: fb_member(a,mode='th133',win=61,gap=3)),
 ('fbmode_square',lambda a: fb_member(a,mode='square',win=61,gap=3)),
 ('fbmode_soft74',lambda a: fb_member(a,mode='soft74',win=61,gap=3)),
 ('fb_th160',    lambda a: fb_member(a,mode='th160',win=61,gap=3)),
 ('lk_q02',      lambda a: lk_member(a,gap=3,quality=0.02,blur=0.0)),
 ('lk_g2',       lambda a: lk_member(a,gap=2,quality=0.02,blur=0.0)),
 ('lk_q005',     lambda a: lk_member(a,gap=3,quality=0.005,blur=0.0)),
 ('bm_raw',      lambda a: advect_from_last(a[-1],block_flow(a[9],a[12],mode='raw',gap=3))),
]
DEFAULT_WEIGHTS = {
 'fb61g3':1.0,'fb41g3':0.7,'fb61g4':0.7,'fb61g2':0.5,'fb61g3_g50':0.5,'fb61g3_s09':0.5,
 'fbmode_th133':0.8,'fbmode_square':0.5,'fbmode_soft74':0.3,'fb_th160':0.2,
 'lk_q02':0.8,'lk_g2':0.6,'lk_q005':0.3,'bm_raw':0.3,
}

def compute_all_members(a, methods=None):
    out={}
    for name,fn in MEMBERS:
        if methods is None or name in methods:
            out[name]=fn(a)
    return out
