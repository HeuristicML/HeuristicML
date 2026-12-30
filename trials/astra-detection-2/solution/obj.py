from fusion import *

def seg(img,b,size=226):
    h,w=img.shape[:2];r=size/max(w,h);W=round(w*r);H=round(h*r)
    a=cv2.cvtColor(cv2.resize(img,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2LAB)
    a=cv2.GaussianBlur(a,(5,5),.67)
    bb=b[:,:4]*np.array([W/w,H/h,W/w,H/h],f32)
    sf=np.empty((len(b),24),f32)
    lib.segments_stats(W,H,p(a),len(b),p(bb),p(sf))
    return sf

def objfeatures(b,o,z):
    w,h=b[0,2:4];l,t,r,a=b[:,:4].T;ww=(r-l);hh=a-t
    cx=(l+r)/w-1;cy=(a+t)/h-1;cen=(cx*cx+cy*cy)**.5
    ez=o[:,0];s=ez.std()+.01
    x=np.column_stack([ww/w,hh/h,np.abs(cx),cy,cen,areas(b)/(w*h),np.log(ww/hh),np.abs(np.log(ww/hh)),
         np.minimum(np.minimum(l,t),np.minimum(w-r,h-a)), (ez-ez.mean())/s, ez/s,ez/(ez.max()+.01),o,z])
    return x

def scoreobj(d,full=True):
    def fields(i):return seg(load(d.files[i]),d.boxes[i])
    z=d.batch('segment',fields) if full else [np.empty((len(b),0),f32) for b in d.boxes]
    def feature(i):return objfeatures(*d.P[i],z[i])
    x=np.concatenate([feature(i) for i in range(d.n)])
    y=np.concatenate([iou(d.boxes[i][:,None,:],g[None,g[:,5]==0,:]).max(1,initial=0) for i,g in enumerate(d.targets)])
    offsets=np.cumsum([len(b) for b in d.boxes])
    idx=np.repeat(np.arange(d.n,dtype=i32),np.diff(np.r_[0,offsets[:d.n]]))
    # objectness-only forest
    f=Forest().fit(x,y,idx,k=104,leaf=27,center=.5,width=.12,bg=.135,mtry=9,sample=.57,depth=15,bins=96)
    train=f.predict(x,idx);del x
    test=f.predict(np.concatenate([feature(i) for i in range(d.n,len(d.files))]))
    pc=np.split(np.r_[train,test],offsets[:-1]);return pc,z
