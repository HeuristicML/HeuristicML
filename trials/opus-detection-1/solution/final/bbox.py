from fasteval import *
from stage1 import *
def fit_bbox(data,props,G=8,lo=.5,lam=3e-3,maxw=60):
    """closed-form box refinement per class, shrunk towards a class-independent solution"""
    D=G*G*24+16; ix=mirror_index(G); parts_=[]; loc=threading.local()
    def f(i):
        if not hasattr(loc,'S'): loc.S=(np.zeros((20,D,D),np.float32),np.zeros((20,D,4),np.float64),np.zeros(20)); parts_.append(loc.S)
        A,B,n=loc.S; a=data.ann[i]; a=a[a[:,1]==0]
        if not len(a): return
        b=props[i][0]; m=iou(b,a[:,2:]); r=np.random.RandomState(i); J=[];G_=[];Cc=[]
        for c in np.unique(a[:,0]).astype(int):
            g=np.nonzero(a[:,0]==c)[0]; mm=m[:,g]; j=np.nonzero(mm.max(1)>=lo)[0]; j=r.permutation(j)[:maxw*len(g)]; J.append(j); G_.append(a[g[mm[j].argmax(1)],2:]); Cc.append(np.full(len(j),c))
        J=np.concatenate(J); G_=np.concatenate(G_); Cc=np.concatenate(Cc)
        if not len(J): return
        X=grid_feat(data.img(i),b[J],G); T=box_delta(b[J],G_)
        for c in np.unique(Cc): j=Cc==c; A[c]+=X[j].T@X[j]; B[c]+=X[j].T@T[j]; n[c]+=j.sum()
    with blas(1): pmap(f,data.n)
    A=sum(s[0].astype(np.float64) for s in parts_); B=sum(s[1] for s in parts_); n=sum(s[2] for s in parts_)
    A=A+A[:,ix][:,:,ix]; Bm=B[:,ix].copy(); Bm[:,:,0]*=-1; B=B+Bm; n=2*n
    As=A.sum(0); reg=lam*np.trace(As)/D/n.sum(); W0=sla.solve(As/n.sum()+reg*np.eye(D),B.sum(0)/n.sum(),assume_a='pos'); W=[]
    k0=3000. # prior strength in windows
    for c in range(20): 
        S=(A[c]+k0*(As/n.sum()))/(n[c]+k0); R=(B[c]+k0*(B.sum(0)/n.sum()))/(n[c]+k0); W.append(sla.solve(S+reg*np.eye(D),R,assume_a='pos'))
    return np.array(W,np.float32),W0.astype(np.float32),n
def box_delta(b,g):
    w,h=b[:,2]-b[:,0]+1,b[:,3]-b[:,1]+1; gw,gh=g[:,2]-g[:,0]+1,g[:,3]-g[:,1]+1
    return np.stack([((g[:,0]+g[:,2])-(b[:,0]+b[:,2]))/2/w,((g[:,1]+g[:,3])-(b[:,1]+b[:,3]))/2/h,np.log(gw/w),np.log(gh/h)],1)
def box_apply(b,t,H,W):
    w,h=b[:,2]-b[:,0]+1,b[:,3]-b[:,1]+1; cx=(b[:,0]+b[:,2])/2+t[:,0]*w; cy=(b[:,1]+b[:,3])/2+t[:,1]*h; nw=w*np.exp(np.clip(t[:,2],-.7,.7)); nh=h*np.exp(np.clip(t[:,3],-.7,.7))
    r=np.stack([cx-(nw-1)/2,cy-(nh-1)/2,cx+(nw-1)/2,cy+(nh-1)/2],1); r[:,0::2]=np.clip(r[:,0::2],0,W-1); r[:,1::2]=np.clip(r[:,1::2],0,H-1); return np.maximum(r,np.concatenate([r[:,:2],r[:,:2]],1)).astype(np.float32)
def eval_boxes(scores,cboxes,anns,off=0,thr=.3,top=40,vote=None):
    """per-class boxes: cboxes[i] is n x 20 x 4"""
    N=len(scores)
    def f(c):
        I=[];S=[];B=[]
        for i in range(N):
            v=scores[i][:,off+c].astype(np.float64); b=cboxes[i][:,c].astype(np.float64); k=nms_nb(b,v,thr,top,300); bb=b[k]
            if vote is not None:
                m=iou(bb,b); w=np.exp((v[None]-v[k][:,None])*vote[1])*(m>=vote[0]); bb=(w@b)/w.sum(1,keepdims=True)
            I.append(np.full(len(k),i)); S.append(v[k]); B.append(bb)
        g=gtarr(anns,c); return match_ap(np.concatenate(I),np.concatenate(S),np.concatenate(B).astype(np.float64),g[0],g[1],g[2],N)
    r=pmap(f,20); return np.array([x[0] for x in r]),np.array([x[1] for x in r])
if __name__=='__main__':
    loadlib(); loadgrid(); tr=Data(['/data/train']); dv=Data(['/data/dev']); ptr_=get_props(tr,'/work/cache/ptr.pkl'); sub,S,bx,s1=pickle.load(open('/work/cache/s2.pkl','rb')); an=[dv.ann[i] for i in sub]; log('load')
    WB,W0,n=fit_bbox(tr,ptr_); log('bbox fit',n.astype(int)); pickle.dump((WB,W0),open('/work/cache/wb.pkl','wb'))
    q=np.quantile(np.concatenate(s1),.999,0)-np.quantile(np.concatenate(s1),.5,0); g=lambda a,k:a[:,20*k:20*k+20]; F=[.5*g(a,2)+.5*g(a,3)+.35*b/q for a,b in zip(S,s1)]
    show('base',fast_eval(F,bx,an))
    def ap(q): 
        im=dv.img(sub[q]); H,W=im.shape[:2]; X=grid_feat(im,bx[q]); return np.stack([box_apply(bx[q],X@WB[c],H,W) for c in range(20)],1),box_apply(bx[q],X@W0,H,W)
    with blas(1): R=pmap(ap,len(sub))
    cb=[r[0] for r in R]; log('applied')
    show('class bbox',eval_boxes(F,cb,an)); show('shared bbox',eval_boxes(F,[np.repeat(r[1][:,None],20,1) for r in R],an))
    b0=[np.repeat(b[:,None],20,1) for b in bx]; show('vote .5/4 on raw',eval_boxes(F,b0,an,vote=(.5,4))); 
    for v in ((.5,2),(.5,4),(.6,4),(.5,8)): show('class bbox+vote %s'%(v,),eval_boxes(F,cb,an,vote=v))
    hb=[.5*(a+b) for a,b in zip(cb,b0)]; show('half bbox',eval_boxes(F,hb,an)); show('half bbox + vote',eval_boxes(F,hb,an,vote=(.5,4)))
