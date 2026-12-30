from maskf import *
NB=20
_mel=lambda f:2595*np.log10(1+f/700.); 
def melfb():
    e=np.linspace(_mel(60),_mel(3900),NB+2); f=_mel(np.arange(K)*8000/N); W=np.zeros((NB,K),np.float32)
    for b in range(NB): W[b]=np.clip(np.minimum((f-e[b])/(e[b+1]-e[b]),(e[b+2]-f)/(e[b+2]-e[b+1])),0,None)
    return W/np.maximum(W.sum(1,keepdims=True),1e-6)
MEL=melfb()
MAXSEG=9
def seg_index(path,Rj=6,mx=None):
    cons=contours(path,Rj); T=len(path); ed=np.zeros(T+1,int); cid=-np.ones((T,2),int)
    for i,(k,s,e) in enumerate(cons): ed[s]=1; ed[e]=1; cid[s:e,k]=i
    act=(cid>=0).any(1); b=np.r_[np.where((ed[:T]>0)|(np.arange(T)==0))[0],T]; mx=mx or MAXSEG
    for u,v in zip(b[:-1],b[1:]):
        n=int(np.ceil((v-u)/mx)) if act[u] else 1
        if n>1: ed[np.linspace(u,v,n+1).astype(int)[1:-1]]=1
    sg=np.cumsum(ed)[:T]; return sg-sg[0],cid
def seg_feats(path,pf,X,M,sg,cid):
    """per segment/stream descriptors"""
    n=sg.max()+1; T=len(path); pw=np.abs(X)**2; gmax=pw.sum(1).max()+1e-12
    B=np.stack([(pw*M**2)@MEL.T,(pw*(1-M)**2)@MEL.T],1)+1e-10*gmax  # T,2,NB
    Bt=(pw@MEL.T)[:,None]+1e-10*gmax
    st=np.r_[0,np.where(np.diff(sg))[0]+1]; en=np.r_[st[1:],T]
    d=dict(st=st,en=en,n=n)
    act=np.zeros((n,2),bool); pm=np.zeros((n,2)); ps=np.zeros((n,2)); pe=np.zeros((n,2)); E=np.zeros((n,2,NB)); Rl=np.zeros((n,2,NB)); Es=np.zeros((n,2,NB)); Ee=np.zeros((n,2,NB)); C=-np.ones((n,2),int); eng=np.zeros((n,2))
    lp=np.where(pf>0,np.log2(np.maximum(pf,1)),0)
    for s in range(n):
        a,b=st[s],en[s]; act[s]=cid[a]>=0; C[s]=cid[a]
        bb=B[a:b]; tt=Bt[a:b]; e=bb.sum(2); eng[s]=e.sum(0)
        E[s]=np.log(bb.sum(0)/(b-a)); Rl[s]=bb.sum(0)/tt.sum(0); m=min(2,b-a); Es[s]=np.log(bb[:m].mean(0)); Ee[s]=np.log(bb[-m:].mean(0))
        w=e+1e-9*gmax; pm[s]=(w*lp[a:b]).sum(0)/w.sum(0); ps[s]=lp[a]; pe[s]=lp[b-1]
    d.update(act=act,pm=pm,ps=ps,pe=pe,E=E,R=Rl,Es=Es,Ee=Ee,C=C,eng=eng/gmax); return d
def track0(x,BZ,fh):
    y,_,_=yspec(x); L=fh.loc(fh.score(y)); L[:,1:,1:]+=BZ['B']; path,_=fh.vit(L); return y,L,path
