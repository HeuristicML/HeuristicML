from trainer import *
det.gr=None
def loadgrid(d='/work'):
    det.gr=C.CDLL(d+'/libgrid.so'); det.gr.integ_new.restype=C.c_void_p; det.gr.integ_free.argtypes=[C.c_void_p]
def grid_feat(img,box,G=8,pad=0.05,I=None):
    H,W=img.shape[:2]; h=C.c_void_p(det.gr.integ_new(ptr(img,C.c_uint8),H,W)); box=np.ascontiguousarray(box,np.float32); out=np.empty((len(box),G*G*24+16),np.float32)
    det.gr.grid_desc(h,H,W,ptr(box,C.c_float),len(box),G,C.c_float(pad),ptr(out,C.c_float)); det.gr.integ_free(h); return out
def mirror_index(G=8):
    """feature permutation induced by a left-right flip"""
    D=G*G*24+16; ix=np.arange(D)
    ang=np.array([0,8,7,6,5,4,3,2,1])  # soft-binned unsigned orientation k -> -k mod 9
    for y in range(G):
        for x in range(G):
            a=(y*G+x)*24; b=(y*G+G-1-x)*24
            ix[a:a+9]=b+ang; ix[a+9:a+18]=b+9+ang; ix[a+18:a+24]=b+18+np.arange(6)
    b=G*G*24; ix[b+9]=b+11; ix[b+11]=b+9; return ix
EDGE=np.array([-.75,-.25,.25,.75])
def abin(b): return np.searchsorted(EDGE,np.log((b[:,2]-b[:,0]+1)/(b[:,3]-b[:,1]+1)))
def target(ov): return np.clip((ov-.3)/.4,0,1)
def fit_stage1(data,props,G=8,lam=2e-4,pad=.05):
    D=G*G*24+16; nb=len(EDGE)+1; ix=mirror_index(G); loc=threading.local(); acc=[]
    def f(i):
        if not hasattr(loc,'A'): loc.A=np.zeros((nb,D,D),np.float32); loc.B=np.zeros((nb,D,21),np.float64); loc.n=np.zeros(nb); loc.c=0; acc.append(loc)
        if not hasattr(loc,'S'): loc.S=(loc.A,loc.B,loc.n); acc.append(loc.S)
        a=data.ann[i]; b=np.concatenate([props[i][0],a[a[:,1]==0][:,2:]]) if len(a) else props[i][0]; X=grid_feat(data.img(i),b,G,pad); ov,dv=ovl(b,a); T=target(ov); T=np.concatenate([T,T.max(1,keepdims=True)],1); ok=dv.max(1)<.4; k=abin(b)
        for q in range(nb):
            j=np.nonzero((k==q)&ok)[0]
            if len(j): x=X[j]; loc.A[q]+=x.T@x; loc.B[q]+=x.T@T[j]; loc.n[q]+=len(j)
    with blas(1): pmap(f,data.n)
    A=sum(s[0].astype(np.float64) for s in acc if isinstance(s,tuple)); B=sum(s[1] for s in acc if isinstance(s,tuple)); n=sum(s[2] for s in acc if isinstance(s,tuple)); W=[]
    A=A+A[:,ix][:,:,ix]; B=B+B[:,ix]; Ap=A.sum(0)
    for q in range(nb):
        S=A[q]/(2*n[q]); R=B[q]/(2*n[q]); d=np.full(D,lam*np.trace(S)/D); d[-16]=1e-7; W.append(sla.solve(S+np.diag(d),R,assume_a='pos'))
    return np.array(W,np.float32),n
def score_stage1(img,b,W,G=8,pad=.05):
    X=grid_feat(img,b,G,pad); k=abin(b); s=np.empty((len(b),21),np.float32)
    for q in range(len(W)):
        j=np.nonzero(k==q)[0]
        if len(j): s[j]=X[j]@W[q]
    return s
if __name__=='__main__':
    loadlib(); loadgrid(); tr=Data(['/data/train']); dv=Data(['/data/dev']); ptr_=get_props(tr,'/work/cache/ptr.pkl'); pdv=get_props(dv,'/work/cache/pdv.pkl'); log('loaded')
    im=tr.img(3); ix=mirror_index(); b=ptr_[3][0]; X=grid_feat(im,b); W=im.shape[1]; bf=b.copy(); bf[:,[0,2]]=W-1-b[:,[2,0]]; Xf=grid_feat(np.ascontiguousarray(im[:,::-1]),bf); log('mirror check',np.abs(Xf-X[:,ix]).mean(),np.abs(X).mean(),np.abs(Xf-X).mean())
    W1,n=fit_stage1(tr,ptr_); log('fit',n); pickle.dump(W1,open('/work/cache/w1.pkl','wb'))
    with blas(1): S=pmap(lambda i:score_stage1(dv.img(i),pdv[i][0],W1),dv.n)
    log('scored'); pickle.dump(S,open('/work/cache/s1dv.pkl','wb'),4); bx=[p[0] for p in pdv]; show('stage1',evaluate(S,bx,dv.ann))
    sd=np.concatenate(S[::10]).std(0); mu=np.concatenate(S[::10]).mean(0); qh=np.quantile(np.concatenate(S[::10]),.999,0); print('q',np.round(qh,3))
    for N in (100,200,300,400,600):
        r=[[] for _ in range(20)]
        for s,b,a in zip(S,bx,dv.ann):
            a=a[a[:,1]==0]
            if len(a)==0: continue
            z=((s[:,:20]-mu[:20])/sd[:20]); z=np.concatenate([np.argsort(np.argsort(-z,0),0),(np.argsort(np.argsort(-s[:,20]))/8)[:,None]],1).min(1); k=np.argsort(z)[:N]; m=iou(a[:,2:],b[k]).max(1)
            for c,v in zip(a[:,0].astype(int),m): r[c].append(v)
        print(N,'recall %.3f'%np.mean([np.mean(np.array(x)>=.5) for x in r]))
