"""End-to-end detector: grouping proposals -> closed-form grid templates -> Fisher statistics with dual ridge solves -> box refinement, NMS, voting."""
from bbox import *
import subprocess, tempfile, json, gc
CFG=dict(nwin=600,nmine=300,lam=.45,bctx=.5,ws1=.2,wrbf=.3,wmax=.18,cap=29000,nhi=2500,nflip=2500,nneg=4000,person=.45,mneg=5000,pad=.1,K=[96,64],tw=[1.,.7],tsub=1,trsub=1,cache='',hold=0,dump='',rounds=2,limits=[1500,1850,2350],tend=3200)
CFG.update(json.loads(os.environ.get('DETCFG','{}')))
def build():
    """compile into the first directory that permits executable mappings, load, then remove the build directory"""
    import shutil
    err=None
    for base in (HERE,os.environ.get('OUT_DIR','/output'),'/work',tempfile.gettempdir(),'/dev/shm','/var/tmp'):
        d=None
        try:
            d=tempfile.mkdtemp(prefix='build_',dir=base)
            pmap(lambda n:subprocess.check_call(['g++','-O3','-march=native','-ffast-math','-std=c++17','-shared','-fPIC','-o',f'{d}/lib{n}.so',f'{HERE}/{n}.cpp']),['ss','feat','grid'])
            loadlib(d); loadgrid(d); shutil.rmtree(d,ignore_errors=True); return
        except Exception as e:
            err=e
            if d: shutil.rmtree(d,ignore_errors=True)
    raise err
def rank_windows(s,mu,sd,N):
    z=(s[:,:20]-mu[:20])/np.maximum(sd[:20],1e-9); z=np.concatenate([np.argsort(np.argsort(-z,0),0),(np.argsort(np.argsort(-s[:,20]))/8)[:,None]],1).min(1); return np.argsort(z,kind='stable')[:N]
def padb(b,H,W,p):
    w,h=b[:,2]-b[:,0]+1,b[:,3]-b[:,1]+1; return np.stack([np.maximum(b[:,0]-p*w,0),np.maximum(b[:,1]-p*h,0),np.minimum(b[:,2]+p*w,W-1),np.minimum(b[:,3]+p*h,H-1)],1).astype(np.float32)
def cached(name,f):
    if not CFG['cache']: return f()
    p=f"{CFG['cache']}/{name}.pkl"
    if not os.path.exists(p): r=f(); pickle.dump(r,open(p,'wb'),4); return r
    return pickle.load(open(p,'rb'))
def boxes_only(data):
    def f(k):
        im=data.img(k); b=proposals(im)[0]
        return b if len(b) else np.array([[0,0,im.shape[1]-1,im.shape[0]-1]],np.float32)
    return pmap(f,data.n)
def finish(s,b,WB,im,top=30):
    """per class: refined boxes, greedy suppression, score-weighted voting"""
    H,W=im.shape[:2]; X=grid_feat(im,b); r=[]
    for c in range(20):
        v=s[:,c].astype(np.float64); bb=box_apply(b,X@WB[c],H,W).astype(np.float64); k=nms_nb(bb,v,.27,top,400); m=iou(bb[k],bb); w=np.exp((v[None]-v[k][:,None])*4)*(m>=.45); r.append((v[k],(w@bb)/w.sum(1,keepdims=True)))
    return r
def main():
    tdir=os.environ.get('TEST_DIR','/data/test'); out=os.environ.get('OUT_DIR','/output'); os.makedirs(out,exist_ok=True); build(); log('compiled')
    dirs=['/data/train']
    if os.path.realpath(tdir)!=os.path.realpath('/data/dev/input') and os.path.isdir('/data/dev/Annotations'): dirs.append('/data/dev')
    tr=Data(dirs); te=Data([tdir],img_sub='',ann=False)
    if CFG['hold']: # development only: images of TEST_DIR are left out of the fit
        hs={i[2] for i in te.items}; kp=[j for j,i in enumerate(tr.items) if i[2] not in hs]; tr.items=[tr.items[j] for j in kp]; tr.ann=[tr.ann[j] for j in kp]; tr.n=len(kp)
    if CFG['trsub']>1: tr.items=tr.items[::CFG['trsub']]; tr.ann=tr.ann[::CFG['trsub']]; tr.n=len(tr.items)
    if CFG['tsub']>1: te.items=te.items[::CFG['tsub']]; te.n=len(te.items)
    log('train',tr.n,'test',te.n)
    ptr_=cached('btr',lambda:boxes_only(tr)); log('train proposals'); pte=cached('bte%d'%CFG['tsub'],lambda:boxes_only(te)); log('test proposals'); pp=[(b,) for b in ptr_]
    W1=cached('w1m',lambda:fit_stage1(tr,pp)[0]); log('grid templates'); WB=cached('wbm',lambda:fit_bbox(tr,pp)[0]); log('box refinement'); NW=CFG['nwin']
    # score statistics from a subset, then keep only the leading windows of every image
    with blas(1):
        z=np.concatenate(pmap(lambda i:score_stage1(tr.img(i),ptr_[i],W1),range(0,tr.n,5))); mu,sd=z.mean(0),z.std(0); qs=np.maximum((np.quantile(z,.999,0)-np.quantile(z,.5,0))[:20],1e-6); del z
        def st1(data,pr,nk):
            def f(i): s=score_stage1(data.img(i),pr[i],W1); k=rank_windows(s,mu,sd,nk); return pr[i][k],s[k,:20]/qs
            return pmap(f,data.n)
        Ttr=st1(tr,ptr_,CFG['nmine']); Tte=st1(te,pte,NW)
    del pte,pp; gc.collect(); log('grid scores')
    def gm():
        parts=[]; S=list(range(0,tr.n,max(1,tr.n//500)))
        for ty,d,K_ in((0,48,CFG['K'][0]),(1,32,CFG['K'][1])): parts.append(fit_pca_gmm(np.concatenate(pmap(raw_sample(lambda j:tr.img(S[j]),ty,60),len(S))),d,K_))
        return parts
    M=Model(cached('gm%d_%d'%tuple(CFG['K']),gm)); o=Opt(4,.04,.7,1.,0.,1,4.,0); tw=CFG['tw']; PD=CFG['pad']; log('mixtures')
    cap=CFG['cap']; P=Pool(M,o,tw,cap); IM=Pool(M,o,tw,tr.n); IM.n=tr.n
    ng=sum(((a[:,1]==0)*np.where(a[:,0]==14,CFG['person'],1)).sum() for a in tr.ann); nf=sum(((a[:,1]==0)*np.where(a[:,0]==14,.2,1)).sum() for a in tr.ann)
    rhi,rfl,rneg=min(1,CFG['nhi']/ng),min(1,CFG['nflip']/nf),CFG['nneg']/tr.n; log('rates',round(ng),rhi,rfl,rneg)
    def enc(i):
        r=np.random.RandomState(i); im=tr.img(i); H,W=im.shape[:2]; b=ptr_[i]; a=tr.ann[i]; F=Feat(M,im); m=ovl(b,a)[0].max(1)
        ga=a[(a[:,1]==0)&((a[:,0]!=14)|(r.rand(len(a))<CFG['person']))]; g=ga[:,2:]; hi=r.permutation(np.nonzero(m>.65)[0])[:r.binomial(len(g),rhi)] if len(g) else []; t=Ttr[i][0][:200]; ov,dv=ovl(t,a); t=t[np.maximum(ov.max(1),dv.max(1))<.5]; lo=r.permutation(len(t))[:int(rneg+r.rand())]
        for B,kd in ((g,0),(b[hi],1),(t[lo],3)):
            if len(B): P.add(*F.encode(padb(B,H,W,PD),o,tw),i,B,*ovl(B,a),kd)
        IM.put(i,*F.encode(np.array([[0,0,W-1,H-1]]),o,tw)); gf=ga[r.rand(len(ga))<np.where(ga[:,0]==14,.2/CFG['person'],1)*rfl][:,2:]
        if len(gf): F=Feat(M,np.ascontiguousarray(im[:,::-1])); B=gf.copy(); B[:,[0,2]]=W-1-gf[:,[2,0]]; P.add(*F.encode(padb(B,H,W,PD),o,tw),i,B,*ovl(gf,a),2)
    pmap(enc,tr.n); n0=P.n; del ptr_; gc.collect(); log('pool',n0,np.bincount(P.kind[:n0]))
    KI=np.zeros((tr.n,tr.n),np.float32); IM.gram(KI); buf=np.zeros(cap*cap,np.float32); bc=CFG['bctx']; KV=lambda n:buf[:n*n].reshape(n,n)
    def grow(a,b):
        # re-strides the leading a x a matrix inside the shared buffer to row length b
        for i in range(a-1,0,-1): buf[i*b:i*b+a]=buf[i*a:i*a+a]
    def extend(a0,a1):
        if a0: grow(a0,a1)
        K=KV(a1); P.gram(K,a0)
        def f(a): e=min(a1,a+500); K[a:e,:a1]+=bc*KI[np.ix_(P.im[a:e],P.im[:a1])]
        pmap(f,range(a0,a1,500))
        if a0: K[:a0,a0:]=K[a0:,:a0].T
    extend(0,n0); log('gram')
    Yt=lambda n:(np.clip((P.ov[:n]-.3)/.4,0,1)*2-1).astype(np.float32)
    def ridge(n,lam): Y=Yt(n); ym=Y.mean(0); return chol_solve_inplace(KV(n),lam,Y-ym),ym
    def primal(al,n):
        W=np.zeros((P.D,32),np.float32); W[:,:20]=P.weights(al,4096); ai=np.zeros((tr.n,20),np.float32); np.add.at(ai,P.im[:n],bc*al); WI=np.zeros((P.D,32),np.float32); WI[:,:20]=IM.weights(ai,8192); return W,WI
    def fvscore(F,b,H,Wd,W,WI): return F.score(padb(b,H,Wd,PD),o,tw,W)+F.score(np.array([[0,0,Wd-1,H-1]]),o,tw,WI)
    n=n0; A1,b1=ridge(n,CFG['lam']); LM=CFG['limits']
    for rd in range(CFG['rounds']):
        if time.time()-T0>LM[rd] or n>=cap: log('mining round skipped'); break
        W,WI=primal(A1,n); log('solve',rd); lim=min(cap,n+(cap-n)//(CFG['rounds']-rd)); take=min(4.,1.15*(lim-n)/tr.n)
        def mine(i):
            r=np.random.RandomState(i+7+rd); b,s1=Ttr[i]; b=b[:CFG['nmine']]; s1=s1[:CFG['nmine']]; a=tr.ann[i]; im=tr.img(i); H,Wd=im.shape[:2]; F=Feat(M,im); s=fvscore(F,b,H,Wd,W,WI)[:,:20]+.2*s1; ov,dv=ovl(b,a); s[(ov>=.3)|(dv>=.3)]=-9; v=[]
            for c in range(20): k=nms_nb(b.astype(np.float64),s[:,c].astype(np.float64),.4,2,300); v+=[(s[j,c],j) for j in k if s[j,c]>-8]
            v=sorted(v,reverse=True); J=list(dict.fromkeys(j for q,j in v if q>.25))[:int(take+r.rand())]
            if J: P.add(*F.encode(padb(b[J],H,Wd,PD),o,tw),i,b[J],ov[J],dv[J],4+rd)
        P.cap=lim; order=np.random.RandomState(rd).permutation(tr.n); pmap(lambda q:mine(int(order[q])) if P.n<lim else None,tr.n); m=P.n; log('mined',m-n); extend(n,m); n=m; log('gram',n); A1,b1=ridge(n,CFG['lam'])
    log('ridge'); K=KV(n); F0=K@A1; A2=np.zeros((n,20),np.float32); B2=np.zeros(20,np.float32); ov,dv=P.ov[:n],P.dv[:n]
    for c in range(20):
        p=np.nonzero(ov[:,c]>=.6)[0]; q=np.nonzero((ov[:,c]<.3)&(dv[:,c]<.3))[0]; q=q[np.argsort(-F0[q,c])[:CFG['mneg']]]; I=np.concatenate([p,q]); y=np.concatenate([np.ones(len(p)),-np.ones(len(q))]).astype(np.float32); w=np.where(y>0,6.,2.).astype(np.float32)
        if len(p)==0: continue
        a,b,f,it=active_ridge(K[np.ix_(I,I)],y,w,4); A2[I,c]=a; B2[c]=b
    log('active ridge'); W,WI=primal(.5*A1+.5*A2,n); bs=.5*b1+.5*B2; log('weights'); ims,pbox,kind,Y=P.im[:n].copy(),P.box[:n].copy(),P.kind[:n].copy(),Yt(n); del P.X,IM.X,KI,K; gc.collect(); RB=None
    if CFG['wrbf']>0 and time.time()-T0<LM[2]:
        # radial-kernel ridge on wide-context grid layouts of the same windows
        G=6; Xg=np.empty((n,G*G*24+16),np.float32); wg=np.ones(G*G*24+16,np.float32); wg[:-16]=np.tile(np.r_[np.ones(18),np.full(6,.6)],G*G); wg[-16:]=np.array([0,1,1,0,0,0,1,1,1,.5,.5,.5,.5,1,3,0])*G*.7; od=np.argsort(ims,kind='stable'); st=np.searchsorted(ims[od],np.arange(tr.n+1))
        def gf_(i):
            j=od[st[i]:st[i+1]]
            if not len(j): return
            im=tr.img(i)
            for fl in (False,True):
                k=j[(kind[j]==2)==fl]
                if len(k): Xg[k]=grid_feat(np.ascontiguousarray(im[:,::-1]) if fl else im,pbox[k],G,.3)*wg
        pmap(gf_,tr.n); x2=(Xg*Xg).sum(1); K=KV(n); np.dot(Xg,Xg.T,out=K); md=x2.mean()*2-2*K[::9,::9].mean(); g_=C.c_float(2.5/md); pmap(lambda a:det.ft.rbf_inplace(ptr(K[a:],C.c_float),ptr(x2[a:],C.c_float),ptr(x2,C.c_float),min(n,a+512)-a,n,C.c_size_t(n),g_),range(0,n,512)); ym=Y.mean(0); ar=chol_solve_inplace(K,.3,Y-ym).astype(np.float32,order='C')
        def RB(im,b): T=grid_feat(im,b,G,.3)*wg; k=T@Xg.T; t2=(T*T).sum(1); det.ft.rbf_inplace(ptr(k,C.c_float),ptr(t2,C.c_float),ptr(x2,C.c_float),len(T),n,C.c_size_t(n),g_); return k@ar+ym
        del K; log('radial ridge')
    del buf; gc.collect()
    def test(i):
        nw=plan(); im=te.img(i); H,Wd=im.shape[:2]; b,s1=Tte[i]; b=b[:nw]; s1=s1[:nw]; s=fvscore(Feat(M,im),b,H,Wd,W,WI)[:,:20]+bs; rb=RB(im,b) if RB else 0*s
        if CFG['dump']: D_[i]=(b,s1,s,rb)
        tot=s+CFG['ws1']*s1+CFG['wrbf']*rb; tot=tot-CFG['wmax']*tot.max(0,keepdims=True) # secondary windows of an image rank below leading ones elsewhere
        r=finish(tot,b,WB,im); prog[0]+=1; prog[1]+=.03+.00027*len(b); return r
    prog=[0,0.]; T1=time.time()
    def plan():
        # window budget per image so that the test pass ends before the deadline; the cost model is rescaled by measured progress
        now=time.time(); sc=(now-T1)/prog[1] if prog[0]>60 else 1.; per=(CFG['tend']-(now-T0))/max(te.n-prog[0],1)/max(sc,.3); return int(np.clip((per-.03)/.00027,12,NW))
    D_={}
    with blas(1): R=pmap(test,te.n)
    log('test scored')
    if CFG['dump']: pickle.dump((te.items,D_,WB),open(CFG['dump'],'wb'),4)
    for c,name in enumerate(CLS):
        al=np.concatenate([x[c][0] for x in R]) if R else np.zeros(0); cut=np.partition(al,-60000)[-60000] if len(al)>60000 else -1e9 # deep tail is irrelevant for AP
        with open(f'{out}/comp3_det_test_{name}.txt','w') as f:
            for i in range(te.n):
                for s,b in zip(*R[i][c]):
                    if s>=cut and np.isfinite(s) and np.isfinite(b).all(): f.write('%s %.5f %.1f %.1f %.1f %.1f\n'%(te.items[i][2],s,b[0]+1,b[1]+1,b[2]+1,b[3]+1))
    log('done')
if __name__=='__main__': main()
