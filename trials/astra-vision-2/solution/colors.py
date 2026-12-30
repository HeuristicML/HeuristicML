"""Color kernels."""
from fisher import *

def color_image(path, dim=240):
    im=image(path);h,w=im.shape[:2]
    return cv2.resize(im,(round(dim*math.sqrt(w/h)),round(dim*math.sqrt(h/w))),interpolation=cv2.INTER_AREA)

def hist_values(im):
    lab=cv2.cvtColor(im,cv2.COLOR_BGR2LAB).astype('f')
    lx=im/255.
    # linear plus nonlinear compression of chroma to include saturated & neutral colors
    uv=np.arcsinh((lab[:,:,1:]-128.)/14.)/4.5+.5
    x=np.concatenate((lab[:,:,:1]/256,uv),axis=-1)
    return x.clip(0.,.999999)

def hist_path(path,dim=128,bins=(6,12)):
    x=hist_values(color_image(path,dim))
    h,w=x.shape[:2]
    y,xs=np.indices((h,w),dtype='f')
    y=(y+.5)/h;xs=(xs+.5)/w
    center=np.exp(-10*((xs-.5)**2+(y-.5)**2))
    ms=[None,center,1.-center,((.5-y)*2).clip(0,None),((y-.5)*2).clip(0,None)]
    out=[]
    for b in bins:
        q=(x*b).astype(np.int32)
        idx=((q[:,:,0]*b+q[:,:,1])*b+q[:,:,2]).ravel()
        feats=[]
        for m in ms:
            H=np.bincount(idx,weights=None if m is None else m.ravel(),minlength=b**3).astype('f')
            feats.append(np.sqrt(H/(H.sum()+1e-8)))
        out.append(np.asarray(feats).ravel())
    return np.concatenate(out)

def run_hist(name='color',workers=4,files=None,**kw):
    if files is None:files=image_files()
    log(name)
    with ThreadPoolExecutor(workers) as pool_:
        features=np.array(list(pool_.map(lambda f:hist_path(f,**kw),files)))
    log(name,features.shape)
    save(name,gram(features))
    log(name,'done')
