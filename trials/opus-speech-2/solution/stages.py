"""Fitting stages. Everything is estimated from the labelled mixtures at run time."""
from group import *
from multiprocessing import Pool
import pickle, time
from scipy.ndimage import uniform_filter1d
G={}
T0=time.time()
def log(*a): print('[%6.0f]'%(time.time()-T0),*a,flush=True)
def cp(n): return os.path.join(CACHE,n)
def crop(z,off,ln): return [q[off:off+ln] for q in z] if ln else z
# ------------------------------------------------------------ stage 1: templates, transition statistics from clean sources
def _clean(a):
    sp,b,off,ln=a; x,s1,s2=crop(load(sp,b),off,ln); g=np.zeros((NPIT,F1)); c=np.zeros((NPIT,F1)); tr=[]
    for s in (s1,s2):
        f0,st=clean_f0(s); S=np.abs(stft(s,HANN,1024))[:,:F1]**0.5; tr.append(f0)
        v=np.where((f0>0)&(st>0.7))[0]; v=v[(v>0)&(v<len(f0)-1)]; pi=np.round(48*np.log2(f0[v]/60)).astype(int)
        for t,p in zip(v,pi):
            n0,n1=f0[t-1],f0[t+1]
            if p<0 or p>=NPIT or n0<=0 or n1<=0 or abs(np.log2(n1/n0))>0.12: continue
            w=max(3,int(round(2*f0[t]/DF))); l=uniform_filter1d(S[t],w,mode='nearest'); ok=l>0.12*l.max(); g[p]+=np.where(ok,S[t]/(l+1e-9),0); c[p]+=ok
    return g.astype(np.float32),c.astype(np.float32),tr
def fit_clean(jobs,R=8):
    with Pool(4) as p: res=p.map(_clean,jobs,chunksize=8)
    g=sum(r[0] for r in res); c=sum(r[1] for r in res); np.savez(cp('templ.npz'),G=g,C=c)
    h=np.zeros(NPIT+1); hist=np.zeros(NPIT); vv=vu=uv=uu=0
    for r in res:
        for f0 in r[2]:
            i=np.where(f0>0,np.clip(np.round(48*np.log2(np.maximum(f0,1)/60)),0,NPIT-1)+1,0).astype(int); a,b=i[:-1],i[1:]; m=(a>0)&(b>0)
            np.add.at(h,np.abs(a-b)[m],1); vv+=m.sum(); vu+=((a>0)&(b==0)).sum(); uv+=((a==0)&(b>0)).sum(); uu+=((a==0)&(b==0)).sum(); np.add.at(hist,i[i>0]-1,1)
    p2=h/h.sum(); far=p2[R+1:].sum(); p2[1:]/=2
    np.savez(cp('trans.npz'),step=p2[:R+1],far=far,pvu=vu/(vv+vu),puv=uv/(uu+uv),hist=hist/hist.sum())
# ------------------------------------------------------------ stage 2: joint pitch prior calibration by count matching
DE=np.array([-1,1,3,6,14,30,45,46,47,48,49,50,74,78,200])
def cells():
    i=np.arange(1,Q); D=np.abs(i[:,None]-i[None]); return np.searchsorted(DE,D,side='left')-1,(np.maximum(i[:,None],i[None])-1)//12,(np.minimum(i[:,None],i[None])-1)//12
DC,MX,MN=cells()
def grid(f): return np.where(f>0,np.clip(np.round(48*np.log2(np.maximum(f,1)/60)),0,NPIT-1)+1,0).astype(int)
def fen(x): return (frames(x)**2).sum(1)
def _bias(a):
    (sp,b,off,ln),(B,l1,l2)=a; x,s1,s2=crop(load(sp,b),off,ln); y,_,_=yspec(x); fh=Fh(l1=l1,l2=l2); L=fh.loc(fh.score(y)); L[:,1:,1:]+=B; path,_=fh.vit(L)
    ea,ec=fen(s1),fen(s2); em=ea+ec; ok=em>1e-3*em.max(); gi=np.stack([grid(clean_f0(s)[0]) for s in (s1,s2)],1); r=10*np.log10((ea+1e-9)/(ec+1e-9)); gi[r<-20,0]=0; gi[r>20,1]=0; out=[]
    for tr in (gi[ok],path[ok]):
        bv=(tr>0).all(1); a,c=tr[bv,0]-1,tr[bv,1]-1
        out+=[np.bincount(DC[a,c],minlength=14),np.bincount(MX[a,c],minlength=11),np.bincount(MN[a,c],minlength=11),np.array([(~(tr>0).any(1)).sum(),((tr>0).sum(1)==1).sum(),bv.sum()])]
    return out
def fit_bias(jobs,iters=8,kap=6.):
    bd,bx,bn=np.zeros(14),np.zeros(11),np.zeros(11); l1,l2=1.0,2.5
    for it in range(iters+1):
        B=(bd[DC]+bx[MX]+bn[MN]).astype(np.float32)
        if it==iters: break
        with Pool(4) as p: R=p.map(_bias,[(j,(B,l1,l2)) for j in jobs],chunksize=4)
        H=[sum(r[k] for r in R) for k in range(8)]; st=1.0 if it<5 else 0.5; lr=lambda a,b:np.log((a/a.sum()*1000+3)/(b/b.sum()*1000+3))
        bd+=st*lr(H[0],H[4]); bx+=st*0.7*lr(H[1],H[5]); bn+=st*0.7*lr(H[2],H[6]); (t0,t1,t2),(p0,p1,p2)=H[3]+50.,H[7]+50.
        l1-=st*(np.log(t1/p1)-np.log(t0/p0))/kap*1.5; l2-=st*(np.log(t2/p2)-np.log(t0/p0))/kap*1.5
    np.savez(cp('bias.npz'),B=B,l1=l1,l2=l2); log('bias',np.round([l1,l2],2),'states',H[3],H[7])
# ------------------------------------------------------------ front end shared by all later stages
def setup():
    init_templates(cp('templ.npz')); G['BZ']=dict(np.load(cp('bias.npz'))); G['FH']=Fh(l1=float(G['BZ']['l1']),l2=float(G['BZ']['l2']))
def front(x):
    y,L,L2,path0,path=decode(x,**DEC); pf=refine(L,path); return y,L,path,Spec(x,y,path,pf)
FE=os.environ.get('SEP_FE','')   # optional development cache of front-end results
def front_mask(x,key=None):
    """decoded pitch path, spectra and local mask; optionally memoised on disk for crops that are visited repeatedly"""
    f=os.path.join(FE,'_'.join(map(str,key))+'.npz') if FE and key is not None else None
    if f and os.path.exists(f):
        try: q=np.load(f); path=q['path'].astype(np.int32); pf=q['pf']; M=q['M'].astype(np.float32)/200-0.1375; y,_,_=yspec(x); return path,Spec(x,y,path,pf),M
        except Exception: pass
    y,L,path,S=front(x); M=S.mask(G['MM'][2],G['MM'][1])
    if f:
        try: np.savez(f+'.tmp.npz',path=path.astype(np.int16),pf=S.pf,M=np.clip(np.round((M+0.1375)*200),0,255).astype(np.uint8)); os.replace(f+'.tmp.npz',f)
        except OSError: pass
    return path,S,M
DEC=dict(w1=0.5,w2=3.0,ew=0.4)
SPK=dict(C=64,Rk=32,sc=0.3)
def orient(sp,sg,A,C,m):
    X=sp.X; e1=(np.abs(A-m*X)**2).sum(1); e2=(np.abs(A-(1-m)*X)**2).sum(1); n=sg.max()+1; return np.bincount(sg,e1,minlength=n),np.bincount(sg,e2,minlength=n)
# ------------------------------------------------------------ stage 3: mask forests
PCL=(-0.3,1.3)
def _mask(a):
    (sp_,b,off,ln),i,nfr,nb=a; rng=np.random.RandomState(i); x,s1,s2=crop(load(sp_,b),off,ln); y,L,path,sp=front(x); A=stft(s1); C=stft(s2); sg,_=seg_index(path)
    E1,E2=orient(sp,sg,A,C,sp.m); sw=(E2<E1)[sg]; S0=np.where(sw[:,None],C,A); psm=np.clip((S0*np.conj(sp.X)).real/(sp.pw+1e-12),*PCL); fe=sp.pw.sum(1); tot=fe.sum(); out=[]
    for na in (2,1):
        fr=np.where((sp.act==na)&(fe>1e-4*fe.max()))[0]
        if len(fr)==0: out.append(None); continue
        fr=np.sort(rng.permutation(fr)[:nfr]); F=sp.feats(fr); p=psm[fr]; p=np.where(sp.ord[fr][:,None]==0,p,1-p); w=sp.pw[fr]
        pr=0.5/K+0.5*np.sqrt(w)/np.sqrt(w).sum(1,keepdims=True); inc=np.minimum(1,pr*nb); sel=rng.rand(*inc.shape)<inc
        out.append((F[sel],p[sel].astype(np.float32),(w/inc/tot*len(sp.pw)/K)[sel].astype(np.float32)))
    return out
def fit_mask(jobs,nfr=60,nb=60,ntree=40):
    setup(); G['CF']=pickle.load(open(cp('cand.pkl'),'rb'))
    with Pool(4) as p: R=p.map(_mask,[(j,i,nfr,nb) for i,j in enumerate(jobs)],chunksize=8)
    log('mask data'); M={}
    for j,na in ((0,2),(1,1)):
        r=[q[j] for q in R if q[j] is not None]; X=np.concatenate([q[0] for q in r]); y=np.concatenate([q[1] for q in r]); w=np.concatenate([q[2] for q in r]); w=np.minimum(w,np.quantile(w,0.9995))
        m=RF().fit(X,y,w,ntree=ntree,mtry=9,frac=0.5,minn=30,maxdepth=18,maxnodes=60000); M[na]=m; log('mask forest',na,X.shape)
    pickle.dump(M,open(cp('mask.pkl'),'wb'))
# ------------------------------------------------------------ stage 4: segment grouping forest
def sdr_stats(sg,X,M,A,C):
    n=sg.max()+1; a=M*X; b=(1-M)*X; r=lambda u,v:np.bincount(sg,(u.real*v.real+u.imag*v.imag).sum(1),minlength=n)
    return np.stack([r(A,a),r(A,b),r(C,a),r(C,b),r(a,a),r(b,b),r(a,b)],1)
def soft_sdr(d,g):
    """SI-SDRi when segment s is assigned with weight g[s] to orientation + ; computed from stored inner products"""
    s=d['ST']; h=1-g; p1=(g*g*s[:,4]+h*h*s[:,5]+2*g*h*s[:,6]).sum(); p2=(h*h*s[:,4]+g*g*s[:,5]+2*g*h*s[:,6]).sum()
    f=lambda c,P,R:10*np.log10(c*c/R/np.maximum(P-c*c/R,1e-9)+1e-8); a1=(g*s[:,0]+h*s[:,1]).sum(); a2=(h*s[:,0]+g*s[:,1]).sum(); c1=(g*s[:,2]+h*s[:,3]).sum(); c2=(h*s[:,2]+g*s[:,3]).sum()
    return max(f(a1,p1,d['PA'])+f(c2,p2,d['PC']),f(a2,p2,d['PA'])+f(c1,p1,d['PC']))/2-d['mix']
def _seg(a):
    x,s1,s2=crop(load(a[0],a[1]),a[2],a[3]); path,S,M=front_mask(x,a); sg,cid=seg_index(path); A=stft(s1); C=stft(s2)
    d=seg_feats(path,S.pf,S.X,M,sg,cid); d['E1'],d['E2']=orient(S,sg,A,C,M); d['id']=a; d['ST']=sdr_stats(sg,S.X,M,A,C); d['PA']=(np.abs(A)**2).sum(); d['PC']=(np.abs(C)**2).sum(); d['mix']=(si_sdr(s1,x)+si_sdr(s2,x))/2
    d['sg']=sg; d['path']=path.astype(np.int16); d['pf']=S.pf; pw=S.pw; d['fb']=np.stack([(pw*M**2)@MEL.T,(pw*(1-M)**2)@MEL.T,pw@MEL.T],1).astype(np.float32); return d
# ------------------------------------------------------------ stage 2b: forest that rescores joint pitch hypotheses
from cand import *
def truth_grid(s1,s2,thr=20):
    ea,ec=fen(s1),fen(s2); gi=np.stack([grid(clean_f0(s)[0]) for s in (s1,s2)],1); r=10*np.log10((ea+1e-9)/(ec+1e-9)); gi[r<-thr,0]=0; gi[r>thr,1]=0; em=ea+ec; gi[em<1e-4*em.max()]=0; return gi,em
def cand_labels(C,gi):
    g=np.sort(gi,1)[:,::-1]; p,q=C[:,:,0],C[:,:,1]; m=lambda a,b:np.where(b[:,None]>0,(a>0)&(np.abs(a-b[:,None])<=2),a==0); return (C[:,:,0]>=0)&m(p,g[:,0])&m(q,g[:,1])
def _cand(a):
    j,i,nf=a; rng=np.random.RandomState(i); x,s1,s2=crop(load(j[0],j[1]),j[2],j[3]); y,_,lv=yspec(x); S,L=score2(G['FH'],y,G['BZ']['B']); path,_,mm=viterbi(G['FH'],L,mm=True); C,F,fe=cand_features(y,lv,x,L,S,mm); gi,em=truth_grid(s1,s2); Y=cand_labels(C,gi)
    fr=np.where(fe>-45)[0]; fr=rng.permutation(fr)[:nf]; keep=Y[fr].copy(); keep[:,:10]=True; keep[:,NPC:NPC+3]=True; keep[:,-1]=True; w=np.where(keep,1.,1/0.3); keep|=rng.rand(*keep.shape)<0.3; keep&=C[fr][:,:,0]>=0
    w=w*(10**(0.03*fe[fr]))[:,None]; return F[fr][keep],Y[fr][keep].astype(np.float32),w[keep].astype(np.float32)
def fit_cand(jobs,nf=120,ntree=60,mtry=16):
    setup()
    with Pool(4) as p: R=p.map(_cand,[(j,i,nf) for i,j in enumerate(jobs)],chunksize=8)
    X=np.concatenate([r[0] for r in R]); y=np.concatenate([r[1] for r in R]); w=np.concatenate([r[2] for r in R]); log('cand data',X.shape,y.mean())
    rf=RF().fit(X,y,w,ntree=ntree,mtry=mtry,frac=0.4,minn=20,maxdepth=17,maxnodes=60000); pickle.dump(rf,open(cp('cand.pkl'),'wb')); log('cand forest',rf.nn[:3],'imp',np.argsort(-rf.imp())[:14])
def decode(x,w1=0.15,w2=1.0,full=False,**kw):
    y,_,lv=yspec(x); fh=G['FH']; S,L=score2(fh,y,G['BZ']['B']); path,_,mm=viterbi(fh,L,mm=True); C,F,fe=cand_features(y,lv,x,L,S,mm); pr=G['CF'].predict(F.reshape(-1,ND_C)).reshape(len(y),NCC); L2=rescore(L,C,pr,w1,w2,fe=fe,**kw); path2,_=viterbi(fh,L2,D=mm)
    return y,L,L2,path,path2
# ------------------------------------------------------------ stage 5/6: grouping posterior and speaker-level context forest
from hyp import *
CTD=lib.ctx_nfeat()
def group_post(d,H=4,mix=(1.,.15,.05),tau=0.3):
    """posterior probability that stream 0 of every segment belongs to speaker 1"""
    n=d['n']
    if n<3 or d['act'].sum()<3: return np.full(n,0.9)
    pl,sm=G['G3']['pl'],G['G3']['sm']; z=prep3(d,pl,sm); c=pair_llr3(z,pl,sm,G['G3']['pair'])
    if len(c[0])==0: return np.full(n,0.9)
    J=Js(n,z,*c); w=segw(d); ps=[]; F=[]
    for r,o in enumerate(optima(mix[0]*J[0]+mix[1]*J[1]+mix[2]*J[2],w,H)): p,o2=chain(((G['G3']['rb'],2),(G['G3']['rc'],3)),d,z,J,o,pl,sm); ps.append(p); F.append(hyp_feats(d,z,J,o2,p,o,r,sm))
    return combine(ps,G['G3']['rk'].predict(np.stack(F)),w,tau) if len(ps)>1 else ps[0]
class Ctx:
    """speaker-oriented view of an utterance; prev is the mask of an earlier context pass"""
    def __init__(s,S,M,sg,p,d,prev=None,ev=None):
        q=p[sg][:,None]; s.S0=S; s.H=np.ascontiguousarray(np.where(q>0.5,M,1-M),dtype=np.float32); s.soft=np.ascontiguousarray(q*M+(1-q)*(1-M),dtype=np.float32); s.cf=np.abs(q[:,0]*2-1).astype(np.float32); s.act=S.act.astype(np.int32); pf=S.pf; s.pf=np.ascontiguousarray(np.where(q>0.5,pf,pf[:,::-1]),dtype=np.float32)
        s.ev=(frame_evidence(G['G3']['sm'],d,p),np.ascontiguousarray(envelope_maps(G['G3']['sm'],d,p),dtype=np.float32)) if ev is None else ev
        if prev is not None: s.H=s.soft; s.soft=np.ascontiguousarray(prev,dtype=np.float32)
        m=np.clip(s.soft,0,1); a=(m*m*S.pw).sum(0); b=((1-m)**2*S.pw).sum(0); k=np.ones(7)/7; a=np.convolve(a/a.sum()+1e-9,k,'same'); b=np.convolve(b/b.sum()+1e-9,k,'same'); s.lt=(10*np.log10(a/b)).astype(np.float32)
        w=np.sqrt(S.pw.sum(1))*(S.act>0); s.g0=float((w*s.cf).sum()/(w.sum()+1e-9)); v=[np.average(np.log2(np.maximum(s.pf[:,k],1)),weights=w*(s.pf[:,k]>0)+1e-12) for k in (0,1)]; s.g1=float(np.clip(abs(v[0]-v[1]),0,2))
    def feats(s,fr):
        fr=np.ascontiguousarray(fr,dtype=np.int32); o=np.empty((len(fr),K,CTD),np.float32); S=s.S0; c=ctypes.c_float; lib.ctx_feats(S.T,K,P(s.soft),P(s.H),P(s.cf),P(s.act),P(S.lp),P(S.pw),P(s.pf),P(s.lt),P(fr),len(fr),c(s.g0),c(s.g1),P(s.ev[0]),P(s.ev[1]),P(o)); return o
    def mask(s,rf):
        L=s.S0.lp; g=L.max(); fm=L.max(1); fr=np.where(fm>g-60)[0]; M=s.soft.copy()
        if len(fr)==0: return M
        F=s.feats(fr).reshape(-1,CTD); l=L[fr]; sel=((l>l.max(1,keepdims=True)-SKIP)&(l>g-SKIP-20)).ravel(); p=M[fr].ravel(); p[sel]=rf.predict(F[sel]); M[fr]=p.reshape(-1,K); return M
def post_cached(d,key):
    f=os.path.join(FE,'_'.join(map(str,key))+'_p.npy') if FE and key is not None else None
    if f and os.path.exists(f):
        try:
            p=np.load(f)
            if len(p)==d['n']: return p
        except Exception: pass
    p=group_post(d)
    if f:
        try: np.save(f+'.tmp.npy',p); os.replace(f+'.tmp.npy',f)
        except OSError: pass
    return p
def upto_group(x,key=None):
    path,S,M=front_mask(x,key); sg,cid=seg_index(path); d=seg_feats(path,S.pf,S.X,M,sg,cid); pw=S.pw; d['sg']=sg; d['path']=path; d['fb']=np.stack([(pw*M**2)@MEL.T,(pw*(1-M)**2)@MEL.T,pw@MEL.T],1).astype(np.float32); return S,M,sg,d
def _ctx(a):
    j,i,nfr,nb,lev=a; rng=np.random.RandomState(i); x,s1,s2=crop(load(j[0],j[1]),j[2],j[3]); S,M,sg,d=upto_group(x,j); p=post_cached(d,j); c=Ctx(S,M,sg,p,d); A=stft(s1); C=stft(s2); X=S.X
    for h in ('CXH','CXH2')[:lev-1]: c=Ctx(S,M,sg,p,d,prev=c.mask(G[h][1-i%2]),ev=c.ev)
    e1=(np.abs(A-c.soft*X)**2).sum(); e2=(np.abs(C-c.soft*X)**2).sum(); T1=A if e1<=e2 else C; psm=np.clip((T1*np.conj(X)).real/(S.pw+1e-12),*PCL); fe=S.pw.sum(1); tot=fe.sum(); fr=np.where(fe>1e-5*fe.max())[0]
    pf=np.sqrt(fe[fr])+0.1*np.sqrt(fe[fr]).mean(); inc_f=np.minimum(1,pf/pf.sum()*nfr); q=rng.rand(len(fr))<inc_f; fr=fr[q]; inc_f=inc_f[q]
    if len(fr)==0: return None
    F=c.feats(fr); w=S.pw[fr]; pr=0.4/K+0.6*np.sqrt(w)/np.sqrt(w).sum(1,keepdims=True); inc=np.minimum(1,pr*nb); sel=rng.rand(*inc.shape)<inc; ww=(w/inc/inc_f[:,None]/tot)[sel]*(0.15/(min(e1,e2)/tot+0.05))
    return F[sel],psm[fr][sel].astype(np.float32),ww.astype(np.float32),c.soft[fr][sel]
def _ctx_fit(R,ntree,seed):
    X=np.concatenate([q[0] for q in R]); y=np.concatenate([q[1] for q in R]); w=np.concatenate([q[2] for q in R]); s=np.concatenate([q[3] for q in R]); w=np.minimum(w,np.quantile(w,0.9995))
    h=int(len(X)*0.92); rf=RF().fit(X[:h],y[:h],w[:h],ntree=ntree,mtry=11,frac=0.5,minn=40,maxdepth=18,maxnodes=60000,seed=seed); f=lambda p:(w[h:]*(y[h:]-p)**2).sum()/w[h:].sum(); log('ctx forest',X.shape,'heldout wmse before %.4f after %.4f'%(f(s[h:]),f(rf.predict(X[h:]))),'top',np.argsort(-rf.imp())[:10]); return rf
def fit_ctx(jobs,nfr=100,nb=50,ntree=40,levels=3):
    """stacked context forests; every level is trained on cross-fitted outputs of the previous one"""
    for l in range(1,levels+1):
        with Pool(4) as p: R=[r if r is not None else tuple(np.zeros((0,CTD) if k==0 else 0,np.float32) for k in range(4)) for r in p.map(_ctx,[(j,i,nfr,nb,l) for i,j in enumerate(jobs)],chunksize=4)]
        rf=_ctx_fit(R,ntree,l); n='' if l==1 else str(l); pickle.dump(rf,open(cp(f'ctx{n}.pkl'),'wb'))
        if l<levels: G['CXH'+n]=[_ctx_fit(R[0::2],24,10*l+2),_ctx_fit(R[1::2],24,10*l+3)]
        R=None
def load_models():
    setup(); L=lambda n:pickle.load(open(cp(n),'rb')); G['CF']=L('cand.pkl'); G['MM']=L('mask.pkl'); G['G3']=L('g3.pkl')
    for k,n in (('CX','ctx.pkl'),('CX2','ctx2.pkl'),('CX3','ctx3.pkl')):
        if os.path.exists(cp(n)): G[k]=L(n)
def separate(x,ret=False,key=None):
    S,M,sg,d=upto_group(x,key); p=post_cached(d,key); c=Ctx(S,M,sg,p,d); ms=[c.soft]
    if 'CX' in G: ms.append(c.mask(G['CX']))
    for k in ('CX2','CX3'):
        if k in G: ms.append(Ctx(S,M,sg,p,d,prev=ms[-1],ev=c.ev).mask(G[k]))
    if ret: return [istft(m*S.X,len(x)) for m in ms],ms,S
    e=istft(ms[-1]*S.X,len(x)); return e,x-e
def make_jobs(split,names,lo,hi,seed=0,maxcrop=1,skip=2000):
    """random crops (split, name, offset, length) that always contain signal"""
    r=np.random.RandomState(seed); out=[]
    for b in names:
        T=sf.info(f'/data/{split}/input/{b}').frames; pos=min(skip,max(0,T-lo))
        for _ in range(maxcrop):
            ln=int(r.randint(lo,hi+1)) if hi>lo else lo
            if T-pos<lo: break
            ln=min(ln,T-pos); out.append((split,b,int(pos),ln)); pos+=ln
    return out

# ------------------------------------------------------------ fitting of the grouping models
MIX=(1.,.15,.1)
def _lab(d,z): o=np.where(d['E2']<d['E1'],-1,1); z['lab']=np.where(z['k']==0,1,-1)*o[z['s']]; z['conf']=(np.abs(d['E1']-d['E2'])/(d['E1']+d['E2']+1e-9))[z['s']]; return z
def frames_lab(d):
    o=np.where(d['E2']<d['E1'],1,0)[d['sg']]; cf=(np.abs(d['E1']-d['E2'])/(d['E1']+d['E2']+1e-9))[d['sg']]; out=[]
    for k in (0,1):
        ok=(d['path'][:,k]>0)&(cf>0.3); x,r=frame_env(d['fb'],k); e=d['fb'][:,2].sum(1); ok&=(r.mean(1)>0.25)&(e>1e-4*e.max()); out.append((x[ok],r[ok],(k^o)[ok]))
    return tuple(np.concatenate([q[c] for q in out]) for c in range(3))
def _sst(q):
    a,n=q; X,Rh,I,m=G['FX']; return m.stats(X[a:a+8000],Rh[a:a+8000],I[a:a+8000],n)
def fit_spk(ds,C=32,Rk=20,sc=0.3):
    FL=[frames_lab(d) for d in ds]; X=np.concatenate([f[0] for f in FL]); Rh=np.concatenate([f[1] for f in FL]); I=np.concatenate([2*i+f[2] for i,f in enumerate(FL)]); m=SpkModel(C,Rk,sc); sub=np.random.RandomState(0).choice(len(X),min(80000,len(X)),False); m.fit_ubm(X[sub],Rh[sub]); n=2*len(ds); N=np.zeros((n,C*NB)); F=np.zeros_like(N)
    for a in range(0,len(X),20000):
        lo=I[a:a+20000].min(); hi=I[a:a+20000].max()+1; n_,f_=m.stats(X[a:a+20000],Rh[a:a+20000],I[a:a+20000]-lo,hi-lo); N[lo:hi]+=n_; F[lo:hi]+=f_
    ok=N.sum(1)>0; m.fit_factors(N[ok],F[ok]); m.U=None; return m
def _prep(d): return _lab(d,prep3(d,G['pl'],G['sm']))
def _pf(q):
    z,seed,far=q; rng=np.random.RandomState(seed); i,j=allpairs(z)
    if len(i)==0: return None
    gap=z['st'][j]-z['en'][i]; p=np.where(gap<10,1.,far); m=rng.rand(len(i))<p; i,j=i[m],j[m]; return pair_feats3(z,G['pl'],G['sm'],i,j),z['lab'][i]==z['lab'][j],np.sqrt(np.minimum(z['eng'][i],z['eng'][j])+1e-4)*np.minimum(z['conf'][i],z['conf'][j])/p[m]**0.5
def _stack(D): D=[q for q in D if q is not None]; return np.concatenate([q[0] for q in D]).astype(np.float32),np.concatenate([q[1] for q in D]).astype(np.float32),np.concatenate([q[2] for q in D]).astype(np.float32)
def fit_pairs(D,seed=0,nt=60): return RF().fit(*_stack(D),ntree=nt,mtry=9,frac=0.4,minn=100,maxdepth=14,seed=seed+1)
def fitB(D,seed=1,nt=100): return RF().fit(*_stack(D),ntree=nt,mtry=6,frac=0.5,minn=40,maxdepth=12,seed=seed)
def _start(q):
    d,z,k,H=q; J=Js(d['n'],z,*pair_llr3(z,G['pl'],G['sm'],G['RFS'][k])); return J,optima(MIX[0]*J[0]+MIX[1]*J[1]+MIX[2]*J[2],segw(d),H)
def _bfe(q):
    d,z,J,os_=q; out=[]
    if d['n']<3: return None
    e0=np.where(d['E2']<d['E1'],-1,1); w=np.abs(d['E1']-d['E2'])
    for o in os_:
        F,S=stageB3(d,z,J,o,G['pl'],G['sm']); e=e0*(1 if (w*e0*o).sum()>=0 else -1); v=w/(d['PA']+d['PC'])+1e-4
        out+=[(np.concatenate([s*F,(s*o)[:,None],S],1),(s*e>0),v) for s in (1,-1)]
    return tuple(np.concatenate([x[k] for x in out]).astype(np.float32) for k in range(3))
def _itB(q):
    d,z,J,os_,k,it=q
    return os_ if d['n']<3 else [chain(((G['RH'][k],it),),d,z,J,o,G['pl'],G['sm'])[1] for o in os_]
def _rank(q):
    d,z,J,os_,k=q
    if d['n']<3: return None
    F=[];y=[]
    for r,o in enumerate(os_): p,o2=chain(((G['RH'][k],2),(G['RHC'][k],3)),d,z,J,o,G['pl'],G['sm']); F.append(hyp_feats(d,z,J,o2,p,o,r,G['sm'])); y.append(soft_sdr(d,p))
    return np.stack(F),np.array(y)-np.mean(y)
def _segs(jobs):
    with Pool(4) as p: R=p.map(_seg,jobs,chunksize=8)
    return [d for d in R if d['act'].sum()>=2]
def fit_group3(jobs_spk,jobs_rf,far=0.25,H=3,nrank=1300):
    """speaker model from jobs_spk; all forests from jobs_rf, whose speakers are unseen by the speaker model"""
    setup(); G['CF']=pickle.load(open(cp('cand.pkl'),'rb')); G['MM']=pickle.load(open(cp('mask.pkl'),'rb')); R=_segs(jobs_spk); log('speaker data',len(R))
    Z0=[_lab(d,streams(d)) for d in R]; X=np.concatenate([z['E'] for z in Z0]); g=np.concatenate([2*i+(z['lab']>0) for i,z in enumerate(Z0)]); w=np.concatenate([np.minimum(z['dur'],15)*(z['conf']>0.3)*(z['R'].mean(1)>0.3) for z in Z0])+1e-6
    u,g=np.unique(g,return_inverse=True); G['pl']=Plda().fit(X,g,w); G['sm']=fit_spk(R,**SPK); log('speaker model'); Z0=None; R=None
    fit_group_forests(_segs(jobs_rf),far,H,nrank)
def fit_group_forests(R,far=0.25,H=3,nrank=1300):
    log('group data',len(R))
    with Pool(4) as p: Z=p.map(_prep,R,chunksize=16)
    for d in R: d.pop('fb',None); d.pop('pf',None)
    with Pool(4) as p: D=p.map(_pf,[(z,i,far) for i,z in enumerate(Z)],chunksize=16)
    G['RFS']=[fit_pairs(D[0::2],0),fit_pairs(D[1::2],1),fit_pairs(D,7,80)]; log('pair forests',sum(len(q[1]) for q in D if q is not None)); D=None
    with Pool(4) as p: S=p.map(_start,[(d,z,1-i%2,H) for i,(d,z) in enumerate(zip(R,Z))],chunksize=8); rows=p.map(_bfe,[(d,z,*s) for d,z,s in zip(R,Z,S)],chunksize=16)
    rb=fitB(rows); G['RH']=[fitB(rows[0::2],2,60),fitB(rows[1::2],3,60)]; log('refinement forest 1')
    with Pool(4) as p: S1=p.map(_itB,[(d,z,s[0],s[1],1-i%2,2) for i,(d,z,s) in enumerate(zip(R,Z,S))],chunksize=16); rows=p.map(_bfe,[(d,z,s[0],o) for d,z,s,o in zip(R,Z,S,S1)],chunksize=16)
    rc=fitB(rows,5); G['RHC']=[fitB(rows[0::2],6,60),fitB(rows[1::2],7,60)]; rows=None; log('refinement forest 2')
    with Pool(4) as p: Rk=[r for r in p.map(_rank,[(d,z,s[0],s[1],1-i%2) for i,(d,z,s) in enumerate(zip(R,Z,S)) if i<nrank],chunksize=8) if r is not None]
    rk=RF().fit(np.concatenate([r[0] for r in Rk]),np.concatenate([r[1] for r in Rk]),None,ntree=200,mtry=5,frac=0.5,minn=10,maxdepth=9)
    pickle.dump(dict(pl=G['pl'],sm=G['sm'],pair=G['RFS'][2],rb=rb,rc=rc,rk=rk),open(cp('g3.pkl'),'wb')); log('grouping models done')
