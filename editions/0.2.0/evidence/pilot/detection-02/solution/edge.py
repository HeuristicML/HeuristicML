"""Learn a local edge predictor from the object masks of the training split."""
from common import *
from PIL import Image as PILImage
ch=libfun('edgelib','channels');fit=libfun('edgelib','maketree');predict=libfun('edgelib','predict')
S=14

def channel(lab):
    h,w=np.array(lab.shape[:2])//2
    z=np.empty((h,w,16),'f')
    ch(h,w,np.ascontiguousarray(lab[:h*2,:w*2]),z)
    return cv2.copyMakeBorder(z,8,8,8,8,cv2.BORDER_REFLECT)

def labimg(im):return cv2.cvtColor(im,cv2.COLOR_BGR2LAB)

def getsamp(x):
    j,m=x
    bgr=m.read()
    mask=np.asarray(PILImage.open(m.mask()))
    if mask.shape!=bgr.shape[:2]:return []
    void=mask==255
    if void.all() or not mask.any():return []
    labels=cv2.distanceTransformWithLabels(void.astype('uint8'),cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)[1]
    mask=mask[~void][labels-1]
    rng=np.random.default_rng(j+3266)
    res=[]
    for scale in (1.,.55):
        im=bgr if scale==1 else cv2.resize(bgr,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        f=channel(labimg(im));h,w=np.array(f.shape[:2])-16
        g=cv2.resize(mask,(2*w,2*h),interpolation=cv2.INTER_NEAREST)
        edge=(cv2.erode(g,None)!=cv2.dilate(g,None)).astype('uint8')
        near=np.where(cv2.dilate(edge,np.ones((9,9),'uint8'))[1::2,1::2].ravel()>0)[0]
        n=1200 if scale==1 else 750
        ind=np.r_[rng.integers(h*w,size=n),rng.choice(near,size=n//3)] if len(near) else rng.integers(h*w,size=n)
        y,x=ind//w,ind%w
        pos=np.stack([((y+8)*(w+16)+x+8)*16,np.full_like(x,(w+16)*16)],axis=1).astype('i')
        patch=np.lib.stride_tricks.sliding_window_view(np.pad(g,S//2,mode='edge'),(S,S))[y*2+1,x*2+1]
        res.append((f.ravel(),pos,patch))
    return res

def trainforest(train,nt=10,n=120000):
    say('edge training')
    samps=[v for a in pmap(getsamp,enumerate([m for m in train if m.mask().is_file()])) for v in a]
    idx=0
    for x,p,m in samps:p[:,0]+=idx;idx+=x.size
    X,pos,mask=map(np.concatenate,zip(*samps));del samps
    assert X.size<2**31
    say('edge data',X.shape,pos.shape)
    def tree(i):
        ids=np.random.default_rng(i+23).permutation(len(pos))[:n].astype('i')
        nodes=np.empty((2*(n//7+1),3),'i');y=np.empty((n//7+1,S*S),'f')
        l=fit(len(ids),i+4877,X,pos,mask,ids,nodes,y)
        return nodes[:2*l-1].copy(),y[:l].copy()
    t=pmap(tree,range(nt),4)
    say('edge trees', [len(y) for _,y in t]);return t

def respond(t,lab,use=4):
    # vote at all sites at stride 2
    h,w=np.array(lab.shape[:2])//2
    z=channel(lab)
    out=np.zeros((h*2+2*S,w*2+2*S),'f')
    p,q=(np.array([a.ctypes.data for a in A],'uint64') for A in zip(*t))
    predict(h,w,z.shape[1]*16,z,len(t),use,p,q,out)
    return out[S-1:S-1+h*2,S-1:S-1+w*2] * (4./(S*S*use))

def edges(t,bgr):
    h,w=bgr.shape[:2]; small=cv2.resize(bgr,(w//2,h//2),interpolation=cv2.INTER_AREA)
    a=respond(t,labimg(bgr)); b=respond(t,labimg(small))
    a=cv2.copyMakeBorder(a,0,h-len(a),0,w-a.shape[1],cv2.BORDER_REPLICATE)
    return cv2.GaussianBlur(a*.58+cv2.resize(b,(w,h))*.53,(3,3),.75)
