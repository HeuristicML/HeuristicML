from common import *
import threading, glob
HERE=os.path.dirname(os.path.abspath(__file__))
class Opt(C.Structure): _fields_=[('G',C.c_int),('rmin',C.c_float),('rmax',C.c_float),('lpow',C.c_float),('mw',C.c_float),('norm',C.c_int),('cw0',C.c_float),('maskcell',C.c_int)]
P=C.POINTER; fp=P(C.c_float); ip=P(C.c_int); u8=P(C.c_uint8); u16=P(C.c_uint16)
def ptr(a,t): return a.ctypes.data_as(P(t))
def loadlib(d='/work'):
    global ss,ft
    ss=C.CDLL(d+'/libss.so'); ft=C.CDLL(d+'/libfeat.so')
    ft.model_new.restype=C.c_void_p; ft.feat_new.restype=C.c_void_p
    ft.feat_free.argtypes=[C.c_void_p]; ft.model_free.argtypes=[C.c_void_p]
def proposals(img,scale=.7,ks=(50,100),strats=(0,1),minside=8,maxn=6000,gstep=4):
    """grouping proposals on a reduced image; label grid is stored on the original-resolution 4px lattice"""
    H,W=img.shape[:2]; h,w=max(24,int(round(H*scale))),max(24,int(round(W*scale))); im=cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
    ims=[cv2.cvtColor(im,cv2.COLOR_BGR2HSV),cv2.cvtColor(im,cv2.COLOR_BGR2LAB)]; sc=np.array([255/180.,1,1,1,1,1],np.float32)
    pp=(u8*2)(*[ptr(i,C.c_uint8) for i in ims]); ks=np.array(ks,np.float32); st=np.array(strats,np.int32); out=np.zeros((maxn,4),np.float32)
    n=2*len(ks); lg=np.zeros((n,h,w),np.uint16); lb=np.zeros((n,4096,4),np.float32)
    m=ss.ss_run(pp,ptr(sc,C.c_float),2,h,w,ptr(ks,C.c_float),len(ks),ptr(st,C.c_int),len(st),minside,ptr(out,C.c_float),maxn,ptr(lg,C.c_uint16),1,ptr(lb,C.c_float),0)
    fx,fy=W/w,H/h
    def up(b):
        b=b.copy(); b[:,0]*=fx; b[:,1]*=fy; b[:,2]=(b[:,2]+1)*fx-1; b[:,3]=(b[:,3]+1)*fy-1; return b
    gh,gw=(H+gstep-1)//gstep,(W+gstep-1)//gstep
    yy=np.clip(((np.arange(gh)*gstep+gstep/2)/fy).astype(int),0,h-1); xx=np.clip(((np.arange(gw)*gstep+gstep/2)/fx).astype(int),0,w-1)
    lg2=lg[:,yy][:,:,xx]; nl=np.array([min(4096,int(l.max())+1) for l in lg],np.int32)
    lbs=[up(lb[i,:nl[i]]) for i in range(n)]
    return up(out[:m]).astype(np.float32),lg2,nl,lbs
SCALES=[1.5,1,.7071,.5,.3536,.25,.1768,.125]
def pyramid(img,scales=SCALES):
    H,W=img.shape[:2]; r=[]; 
    for s in scales:
        h,w=int(round(H*s)),int(round(W*s))
        if min(h,w)<16: h,w=max(16,h),max(16,w)
        r.append(img if s==1 else cv2.resize(img,(w,h),interpolation=cv2.INTER_LINEAR if s>1 else cv2.INTER_AREA))
    return [np.ascontiguousarray(x) for x in r]
class Model:
    def __init__(s,parts):
        """parts: list of dict(raw,mean,proj,mu,var,w)"""
        s.parts=parts; n=len(parts); I=lambda v:(C.c_int*n)(*v); A=lambda k:(fp*n)(*[ptr(p[k],C.c_float) for p in parts])
        s.K=[p['mu'].shape[0] for p in parts]; s.d=[p['mu'].shape[1] for p in parts]
        s.h=C.c_void_p(ft.model_new(n,I([p['mean'].shape[0] for p in parts]),I(s.d),I(s.K),A('mean'),A('proj'),A('mu'),A('var'),A('w')))
    def dim(s,o): nc=o.G**2+1+(1 if o.maskcell else 0); return sum(k*nc*2*d for k,d in zip(s.K,s.d))
class Feat:
    def __init__(s,M,img,prop=None,flip=False):
        H,W=img.shape[:2]; s.M=M; s.H,s.W=H,W
        L=pyramid(img); n=len(L); lv=(u8*n)(*[ptr(x,C.c_uint8) for x in L]); I=lambda v:(C.c_int*n)(*v)
        if prop is not None:
            lg,nl,lbs=prop; ns=len(nl); lb=np.zeros((ns,4096,4),np.float32)
            for i in range(ns):
                b=lbs[i].copy()
                if flip: b[:,[0,2]]=W-1-b[:,[2,0]]
                lb[i,:nl[i]]=b
            if flip: # label lattice mirrored by resampling
                gw=lg.shape[2]; xx=np.clip(((W-1-(np.arange(gw)*4+2))//4).astype(int),0,gw-1); lg=lg[:,:,xx]
            lg=np.ascontiguousarray(lg); nl=np.ascontiguousarray(nl,np.int32)
            s.h=C.c_void_p(ft.feat_new(M.h,H,W,n,lv,I([x.shape[0] for x in L]),I([x.shape[1] for x in L]),ptr(lg,C.c_uint16),4,ptr(lb,C.c_float),ns,ptr(nl,C.c_int)))
        else: s.h=C.c_void_p(ft.feat_new(M.h,H,W,n,lv,I([x.shape[0] for x in L]),I([x.shape[1] for x in L]),None,4,None,0,None))
    def encode(s,box,o,tw):
        box=np.ascontiguousarray(box,np.float32); X=np.empty((len(box),s.M.dim(o)),np.int8); sc=np.empty(len(box),np.float32); tw=np.asarray(tw,np.float32)
        ft.feat_encode(s.h,ptr(box,C.c_float),len(box),C.byref(o),ptr(tw,C.c_float),ptr(X,C.c_int8),ptr(sc,C.c_float)); return X,sc
    def score(s,box,o,tw,Wm):
        box=np.ascontiguousarray(box,np.float32); out=np.empty((len(box),Wm.shape[1]),np.float32); tw=np.asarray(tw,np.float32)
        ft.feat_score(s.h,ptr(box,C.c_float),len(box),C.byref(o),ptr(tw,C.c_float),ptr(Wm,C.c_float),Wm.shape[1],ptr(out,C.c_float)); return out
    def __del__(s):
        if getattr(s,'h',None): ft.feat_free(s.h); s.h=None
def pmap(f,n,nw=4):
    with ThreadPoolExecutor(nw) as ex: return list(ex.map(f,range(n) if isinstance(n,(int,np.integer)) else n))
def raw_sample(imgs,type_,per_level=40,scales=SCALES,seed=0):
    def f(i):
        r=np.random.RandomState(seed+i); img=imgs(i); 
        if r.rand()<.5: img=np.ascontiguousarray(img[:,::-1])
        o=[]
        for x in pyramid(img,scales):
            n=(x.shape[0]//4-3)*(x.shape[1]//4-3)
            if n<1: continue
            st=max(1,n//per_level); raw=128 if type_==0 else 96; b=np.zeros((per_level*2,raw),np.float32)
            m=ft.desc_sample(ptr(x,C.c_uint8),x.shape[0],x.shape[1],type_,st,int(r.randint(st)),ptr(b,C.c_float),per_level*2); o.append(b[:m])
        return np.concatenate(o)
    return f
def fit_pca_gmm(X,d,K,iters=25,seed=0):
    X=X.astype(np.float32); m=X.mean(0); Y=X-m; S=(Y.T@Y).astype(np.float64)/len(Y); w,V=np.linalg.eigh(S); V=V[:,::-1][:,:d]; proj=V.astype(np.float32); Z=Y@proj
    r=np.random.RandomState(seed); n=len(Z); sd=Z.std(0)
    # k-means start (Lloyd) in whitened-ish space, then EM
    A=Z/np.sqrt(sd*sd.mean()); c=A[r.choice(n,K,False)]
    for it in range(12):
        D=-2*A@c.T+(c*c).sum(1); l=D.argmin(1); cnt=np.bincount(l,minlength=K); s=np.zeros_like(c); 
        O=np.zeros((n,K),np.float32); O[np.arange(n),l]=1; s=O.T@A; c=np.where(cnt[:,None]>0,s/np.maximum(cnt,1)[:,None],A[r.choice(n,K)])
    R=O; Z2=Z*Z; gv=Z.var(0)
    for it in range(iters):
        Nk=R.sum(0)+1e-3; w=Nk/Nk.sum(); mu=(R.T@Z)/Nk[:,None]; var=np.maximum((R.T@Z2)/Nk[:,None]-mu*mu,.02*gv)
        L=Z@(mu/var).T-.5*Z2@(1/var).T+(np.log(w)-.5*(np.log(var)+mu*mu/var).sum(1)); L-=L.max(1,keepdims=True); R=np.exp(L); R/=R.sum(1,keepdims=True)
    w=np.maximum(w,1e-4); w/=w.sum(); C_=lambda a:np.ascontiguousarray(a,np.float32)
    return dict(mean=C_(m),proj=C_(proj),mu=C_(mu),var=C_(var),w=C_(w))
def nms(b,s,t=.3,maxk=1000):
    x0,y0,x1,y1=b.T; A=(x1-x0+1)*(y1-y0+1); o=np.argsort(-s); k=[]
    while len(o) and len(k)<maxk:
        i=o[0]; k.append(i); o=o[1:]
        w=np.minimum(x1[i],x1[o])-np.maximum(x0[i],x0[o])+1; h=np.minimum(y1[i],y1[o])-np.maximum(y0[i],y0[o])+1; I=np.maximum(w,0)*np.maximum(h,0); o=o[I/(A[i]+A[o]-I)<=t]
    return np.array(k,int)
def ap11(dets,anns,c):
    """dets: list of (img index, scores, boxes)"""
    im=np.concatenate([np.full(len(s),i) for i,s,b in dets]) if dets else np.zeros(0,int); s=np.concatenate([s for i,s,b in dets]); b=np.concatenate([b for i,s,b in dets])
    npos=0; G={}
    for i,a in enumerate(anns):
        a=a[a[:,0]==c]; npos+=int((a[:,1]==0).sum()); G[i]=(a,np.zeros(len(a),bool))
    ov=np.zeros(len(s)); mt=np.zeros(len(s),int); st=0
    for i,ss_,bb in dets:
        a=G[i][0]
        if len(a) and len(bb): m=iou(bb,a[:,2:]); ov[st:st+len(bb)]=m.max(1); mt[st:st+len(bb)]=m.argmax(1)
        st+=len(bb)
    o=np.argsort(-s,kind='stable'); tp=np.zeros(len(s)); fp_=np.zeros(len(s))
    for r,j in enumerate(o):
        if ov[j]>=.5:
            a,u=G[im[j]]
            if a[mt[j],1]: continue
            if u[mt[j]]: fp_[r]=1
            else: u[mt[j]]=True; tp[r]=1
        else: fp_[r]=1
    tp=np.cumsum(tp); fp_=np.cumsum(fp_); rec=tp/max(npos,1); pr=tp/np.maximum(tp+fp_,1e-9)
    return 100*np.mean([pr[rec>=t].max() if (rec>=t).any() else 0 for t in np.arange(0,1.05,.1)]),rec[-1] if len(rec) else 0
def blas(n):
    import threadpoolctl; return threadpoolctl.threadpool_limits(n)
